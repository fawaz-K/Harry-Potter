"""Immutable builds, durable progress and atomic Qdrant alias publication."""

import json
import logging
import sqlite3
import time

import numpy as np
from qdrant_client import models as m
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from .chunking import hierarchy, offsets, passage
from .config import COLLECTIONS, digest


class Store:
    def __init__(self, root):
        root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(root / "parents.sqlite", check_same_thread=False, timeout=60)
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS parents(id TEXT PRIMARY KEY, body TEXT);
        CREATE TABLE IF NOT EXISTS progress(build TEXT,source TEXT,stats TEXT,PRIMARY KEY(build,source));
        CREATE TABLE IF NOT EXISTS knowledge(build TEXT,kind TEXT,body TEXT,PRIMARY KEY(build,kind));
        """)

    def parent(self, pid):
        row = self.db.execute("SELECT body FROM parents WHERE id=?", (pid,)).fetchone()
        if not row:
            raise KeyError("Missing SQLite parent")
        return json.loads(row[0])


def create(client, name):
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config={
                "dense": m.VectorParams(
                    size=1024,
                    distance=m.Distance.COSINE,
                    hnsw_config=m.HnswConfigDiff(m=16, ef_construct=100),
                ),
                "colbert": m.VectorParams(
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


def inspect(client, store, name, version=None):
    info = client.get_collection(name)
    params = info.config.params
    if (
        set(params.vectors) != {"dense", "colbert"}
        or any(v.size != 1024 for v in params.vectors.values())
        or "sparse" not in params.sparse_vectors
    ):
        raise ValueError("Unexpected vector schema")
    cursor = None
    parents = set()
    count = 0
    books = set()
    while True:
        page, cursor = client.scroll(
            name, limit=128, offset=cursor, with_payload=True, with_vectors=False
        )
        for point in page:
            p = point.payload
            if version and p["corpus_version"] != version:
                raise ValueError("Stale corpus")
            parent = store.parent(p["parent_id"])
            a, b = p["start"] - parent["start"], p["end"] - parent["start"]
            if (
                str(point.id) != p["child_id"]
                or parent["source_id"] != p["source_id"]
                or a < 0
                or b > len(parent["original_text"])
                or parent["original_text"][a:b] != p["original_text"]
            ):
                raise ValueError("Broken child anchor")
            parents.add(p["parent_id"])
            books.add(p["book_id"])
            count += 1
        if cursor is None:
            break
    if count != client.count(name, exact=True).count:
        raise ValueError("Count mismatch")
    return dict(points=count, parents=len(parents), books=sorted(books))


def build_id(cfg, version, exp):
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
    if exp in "CD":
        keys.add("gemini_lite")
    return (
        COLLECTIONS[exp] + "__" + digest([version, cfg.model_dump(include=keys), "chunk-v1"])[:20]
    )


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


def ingest(client, store, model, llm, cfg, version, chapters, exp):
    alias = COLLECTIONS[exp]
    name = build_id(cfg, version, exp)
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
        for p, children in hierarchy(chapter, version, exp, model, cfg, llm):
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
                vectors = model.encode([passage(c) for c in batch])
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
    report = inspect(client, store, name, version)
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
