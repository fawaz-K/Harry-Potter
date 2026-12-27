"""Immutable builds, durable progress and atomic Qdrant alias publication."""

import json
import logging
import sqlite3
import time
from collections import defaultdict

import numpy as np
from qdrant_client import models as m
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from .chunking import child_uuid, hierarchy, offsets, parent_uuid
from .config import COLLECTION, digest


class Store:
    def __init__(self, root):
        root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(root / "parents.sqlite", check_same_thread=False, timeout=60)
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS parents(id TEXT PRIMARY KEY, body TEXT);
        CREATE TABLE IF NOT EXISTS progress(build TEXT,source TEXT,stats TEXT,PRIMARY KEY(build,source));
        """)

    def parent(self, pid):
        row = self.db.execute("SELECT body FROM parents WHERE id=?", (pid,)).fetchone()
        if not row:
            raise KeyError("Missing SQLite parent")
        return json.loads(row[0])


def create(client, name, *, variant="fp32", source=None):
    if variant != "fp32" and (
        variant not in ("fp16", "colbert16") or not source or name != source + "__" + variant
    ):
        raise ValueError("Invalid experimental target")
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            **({"metadata": {"hp_source": source, "hp_variant": variant}} if source else {}),
            vectors_config={
                "dense": m.VectorParams(
                    datatype=m.Datatype.FLOAT16 if variant == "fp16" else None,
                    size=1024,
                    distance=m.Distance.COSINE,
                    hnsw_config=m.HnswConfigDiff(m=16, ef_construct=100),
                ),
                "colbert": m.VectorParams(
                    datatype=m.Datatype.FLOAT16 if variant != "fp32" else None,
                    size=1024,
                    distance=m.Distance.COSINE,
                    on_disk=True,
                    multivector_config=m.MultiVectorConfig(
                        comparator=m.MultiVectorComparator.MAX_SIM
                    ),
                    hnsw_config=m.HnswConfigDiff(m=0, payload_m=0),
                ),
            },
            sparse_vectors_config={
                "sparse": m.SparseVectorParams(index=m.SparseIndexParams(on_disk=False))
            },
        )
    for key in ("book_id", "chapter_number", "parent_id"):
        client.create_payload_index(
            name,
            key,
            m.PayloadSchemaType.KEYWORD if key == "parent_id" else m.PayloadSchemaType.INTEGER,
            wait=True,
        )


def inspect(client, store, name, version, chapters):
    info = client.get_collection(name)
    params = info.config.params
    if (
        set(params.vectors) != {"dense", "colbert"}
        or any(v.size != 1024 for v in params.vectors.values())
        or "sparse" not in params.sparse_vectors
    ):
        raise ValueError("Unexpected vector schema")
    return _verify_records(client, store, chapters, version, name)


def _check_record(record, chapter, version):
    a, b = record["start"], record["end"]
    if (
        record["corpus_version"] != version
        or record["source_id"] != chapter.source_id
        or record["book_id"] != chapter.book_id
        or record["chapter_number"] != chapter.chapter_number
        or record["source_hash"] != chapter.source_hash
        or not 0 <= a < b <= len(chapter.text)
        or record["original_text"] != chapter.text[a:b]
    ):
        raise ValueError(f"Stale or invalid source at {chapter.source_id}")
    return a, b


def _coverage(spans, start, end):
    cursor, previous = start, start - 1
    for a, b in spans:
        if not previous < a <= cursor or not a < b <= end or b < cursor:
            raise ValueError("Out-of-order, incomplete or overlapping duplicate boundaries")
        previous, cursor = a, b
    if cursor != end:
        raise ValueError("Incomplete source coverage")


def _verify_records(client, store, chapters, version, name):
    """Validate stored anchors against the canonical edition, including chapter checkpoints."""
    sources = {c.source_id: c for c in chapters}
    grouped = defaultdict(lambda: defaultdict(list))
    cursor = None
    count = 0
    while True:
        page, cursor = client.scroll(
            name, limit=128, offset=cursor, with_vectors=False, with_payload=True
        )
        for point in page:
            child = point.payload
            source, pid = child["source_id"], child["parent_id"]
            if source not in sources:
                raise ValueError("Unknown chapter in semantic index")
            a, b = _check_record(child, sources[source], version)
            if str(point.id) != child["child_id"] or child_uuid(pid, a, b) != child["child_id"]:
                raise ValueError(f"Invalid child identity at {source}")
            grouped[source][pid].append((child["chunk_index"], a, b))
            count += 1
        if cursor is None:
            break
    if client.count(name, exact=True).count != count:
        raise ValueError("Collection changed during scan")
    checkpoints = {
        s: len(json.loads(stats))
        for s, stats in store.db.execute("SELECT source,stats FROM progress WHERE build=?", (name,))
    }
    parent_count = 0
    for source, chapter in sources.items():
        parents = []
        for pid, rows in grouped[source].items():
            p = store.parent(pid)
            a, b = _check_record(p, chapter, version)
            if p["parent_id"] != pid or parent_uuid(version, source, a, b) != pid:
                raise ValueError(f"Invalid parent at {source}")
            rows.sort()
            if [i for i, _, _ in rows] != list(range(len(rows))):
                raise ValueError("Invalid child sequence")
            children = [(x, y) for _, x, y in rows]
            _coverage(children, a, b)
            parents.append((a, b, children))
        parents.sort()
        _coverage([(a, b) for a, b, _ in parents], 0, len(chapter.text))
        if checkpoints.get(source) != sum(len(row[2]) for row in parents):
            raise ValueError(f"Checkpoint mismatch at {source}")
        parent_count += len(parents)
    return dict(points=count, parents=parent_count, books=sorted({ch.book_id for ch in chapters}))


def build_id(cfg, version):
    keys = {
        "parent",
        "parent_overlap",
        "child",
        "child_overlap",
        "similarity",
        "min_fraction",
        "embed_model",
        "embed_revision",
        "max_length",
    }
    return COLLECTION + "__" + digest([version, cfg.model_dump(include=keys), "chunk-v1"])[:20]


def upsert(client, name, points):
    """Batch by token-vector count to bound REST JSON request size."""
    batches = []
    tokens = 0
    for point in points:
        size = len(point.vector["colbert"])
        if not batches or tokens + size > 1000:
            batches.append([])
            tokens = 0
        batches[-1].append(point)
        tokens += size
    for batch in batches:
        for attempt in range(4):
            try:
                client.upsert(name, batch, wait=True)
                break
            except (ResponseHandlingException, UnexpectedResponse) as exc:
                if attempt == 3 or getattr(exc, "status_code", 503) not in (
                    408,
                    429,
                    502,
                    503,
                    504,
                ):
                    raise
                time.sleep(2**attempt)


def ingest(client, store, model, cfg, version, chapters):
    alias = COLLECTION
    name = build_id(cfg, version)
    if not client.collection_exists(name):
        with store.db:
            store.db.execute("DELETE FROM progress WHERE build=?", (name,))
    create(client, name)
    stats = []
    for chapter in chapters:
        row = store.db.execute(
            "SELECT stats FROM progress WHERE build=? AND source=?", (name, chapter.source_id)
        ).fetchone()
        if row:
            stats += json.loads(row[0])
            continue
        lengths = []
        end = 0
        for p, children in hierarchy(chapter, version, model, cfg):
            if p["start"] > end:
                raise ValueError("Parent coverage gap")
            end = p["end"]
            with store.db:
                store.db.execute(
                    "INSERT OR REPLACE INTO parents VALUES(?,?)", (p["parent_id"], json.dumps(p))
                )
            anchor = p["start"]
            for c in children:
                if c["start"] > anchor:
                    raise ValueError("Child coverage gap")
                anchor = c["end"]
                lengths.append(len(offsets(model.tokenizer, c["original_text"])))
            if anchor != end:
                raise ValueError("Incomplete child coverage")
            for start in range(0, len(children), cfg.batch):
                batch = children[start : start + cfg.batch]
                vectors = model.encode([c["original_text"] for c in batch])
                points = [
                    m.PointStruct(id=c["child_id"], payload=c, vector=v.named())
                    for c, v in zip(batch, vectors, strict=True)
                ]
                upsert(client, name, points)
        if end != len(chapter.text):
            raise ValueError("Incomplete chapter coverage")
        with store.db:
            store.db.execute(
                "INSERT OR REPLACE INTO progress VALUES(?,?,?)",
                (name, chapter.source_id, json.dumps(lengths)),
            )
        logging.getLogger(__name__).info(
            json.dumps(dict(build=name, source=chapter.source_id, children=len(lengths)))
        )
        stats += lengths
    report = inspect(client, store, name, version, chapters)
    if report["points"] != len(stats) or report["books"] != list(range(1, 8)):
        raise ValueError("Incomplete build")
    aliases = {a.alias_name: a.collection_name for a in client.get_aliases().aliases}
    if aliases.get(alias) != name:
        ops = (
            [m.DeleteAliasOperation(delete_alias=m.DeleteAlias(alias_name=alias))]
            if alias in aliases
            else []
        )
        ops.append(
            m.CreateAliasOperation(
                create_alias=m.CreateAlias(alias_name=alias, collection_name=name)
            )
        )
        client.update_collection_aliases(ops)
    return report | dict(
        build=name,
        coverage=1,
        child_tokens_p0_p50_p95_max=np.percentile(stats, [0, 50, 95, 100]).tolist(),
        raw_colbert_bytes=sum(stats) * 4096,
    )
