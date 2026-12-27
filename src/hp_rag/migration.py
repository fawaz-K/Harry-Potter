"""Copy immutable FP32 builds to isolated candidate collections. Never change aliases."""

import json
import logging
import os
import tempfile

import numpy as np
from qdrant_client import models as m

from .config import digest
from .storage import create, upsert


def target_name(source, variant):
    if variant not in ("fp16", "colbert16"):
        raise ValueError("Unknown storage variant")
    return source + "__" + variant


def schema(client, name, variant, source):
    cfg = client.get_collection(name).config
    v = cfg.params.vectors
    if variant != "fp32" and cfg.metadata != {"hp_source": source, "hp_variant": variant}:
        raise ValueError("Refusing an unowned target")
    if set(v) != {"dense", "colbert"} or set(cfg.params.sparse_vectors or {}) != {"sparse"}:
        raise ValueError("Unexpected vector names")
    sparse = cfg.params.sparse_vectors["sparse"].index
    if sparse and sparse.datatype not in (None, m.Datatype.FLOAT32):
        raise ValueError("Sparse index must remain FP32")
    for key, param in v.items():
        half = variant == "fp16" or (variant == "colbert16" and key == "colbert")
        expected = m.Datatype.FLOAT16 if half else m.Datatype.FLOAT32
        if (
            (param.datatype or m.Datatype.FLOAT32) != expected
            or param.size != 1024
            or param.distance != m.Distance.COSINE
        ):
            raise ValueError("Vector precision or shape mismatch")
    multi = v["colbert"].multivector_config
    if (
        not multi
        or multi.comparator != m.MultiVectorComparator.MAX_SIM
        or v["dense"].multivector_config
    ):
        raise ValueError("Incompatible ColBERT schema")


def receipt(cfg, target):
    return cfg.root / "migrations" / (target + ".json")


def search_collection(client, cfg, source):
    variant = cfg.vector_storage
    if variant == "fp32":
        return source
    target = target_name(source, variant)
    path = receipt(cfg, target)
    if not path.is_file():
        raise ValueError("Missing verified migration. Run hp-rag migrate first.")
    record = json.loads(path.read_text(encoding="utf-8"))
    schema(client, target, variant, source)
    n = client.count(source, exact=True).count
    if (
        not n
        or client.count(target, exact=True).count != n
        or record != identity(cfg, source, target, n)
    ):
        raise ValueError("Candidate collection changed or incomplete")
    return target


def identity(cfg, source, target, n):
    return dict(source=source, target=target, points=n, server=digest(cfg.qdrant_url))


def write_receipt(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        json.dump(report, f)
    os.replace(f.name, path)


def verify_point(point, copy, variant):
    if (
        point.id != copy.id
        or point.payload != copy.payload
        or str(point.id) != point.payload["child_id"]
    ):
        raise ValueError("Point identity or source mismatch")
    for name in ("dense", "colbert"):
        original = np.asarray(point.vector[name], np.float32)
        actual = np.asarray(copy.vector[name], np.float32)
        ndim = 1 if name == "dense" else 2
        half = variant == "fp16" or name == "colbert"
        if (
            original.shape != actual.shape
            or original.ndim != ndim
            or not original.size
            or original.shape[-1] != 1024
            or not np.isfinite(original).all()
            or not np.allclose(original, actual, rtol=0.002 if half else 0.00002, atol=2e-6)
        ):
            raise ValueError(f"{name} vector mismatch for {point.id}")

    def sparse(row):
        s = row.vector["sparse"]
        return sorted(zip(s.indices, s.values, strict=True))

    if sparse(point) != sparse(copy):
        raise ValueError("Sparse vector changed")


def migrate(client, cfg, source, variant, count, *, apply=False):
    target = target_name(source, variant)
    aliases = client.get_aliases().aliases
    physical = {c.name for c in client.get_collections().collections}
    if source not in physical or any(target in (a.alias_name, a.collection_name) for a in aliases):
        raise ValueError("Source must be physical and candidate must not be aliased")
    schema(client, source, "fp32", source)
    if not count or count != client.count(source, exact=True).count:
        raise ValueError("Incomplete source")
    if target in physical:
        schema(client, target, variant, source)
    report = identity(cfg, source, target, count)
    if not apply:
        return dict(**report, dry_run=True, existing=target in physical)
    path = receipt(cfg, target)
    write_receipt(path, dict(pending=True))
    create(client, target, variant=variant, source=source)
    schema(client, target, variant, source)
    cursor = None
    checked = copied = 0
    while True:
        page, cursor = client.scroll(
            source, offset=cursor, limit=2, with_payload=True, with_vectors=True
        )

        def fetch(ids):
            return {
                p.id: p
                for p in client.retrieve(target, ids=ids, with_vectors=True, with_payload=True)
            }

        existing = fetch([p.id for p in page]) if page else {}
        pending = [
            m.PointStruct(id=p.id, vector=p.vector, payload=p.payload)
            for p in page
            if p.id not in existing
        ]
        if pending:
            upsert(client, target, pending)
            existing.update(fetch([p.id for p in pending]))
            copied += len(pending)
        for p in page:
            if p.id not in existing:
                raise ValueError("Missing point after copy")
            verify_point(p, existing[p.id], variant)
            checked += 1
        if checked % 100 == 0:
            logging.getLogger(__name__).info("Verified %d of %d", checked, count)
        if cursor is None:
            break
    if checked != count or any(
        client.count(n, exact=True).count != count for n in (source, target)
    ):
        raise ValueError("Collection changed during migration")
    write_receipt(path, report)
    return dict(**report, verified=checked, copied=copied)
