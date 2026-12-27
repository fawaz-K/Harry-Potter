"""Build a local read-only retrieval supplement for the active immutable collection."""

import sqlite3
import uuid

from qdrant_client import QdrantClient

from hp_rag.config import COLLECTION, Settings
from hp_rag.ingest import load
from hp_rag.storage import _check_record, build_id


def main():
    cfg = Settings()
    version, chapters = load(cfg.root / "corpus/manifest.json")
    sources = {c.source_id: c for c in chapters}
    name = build_id(cfg, version)
    client = QdrantClient(url=cfg.qdrant_url, timeout=cfg.timeout)
    if not any(
        a.alias_name == COLLECTION and a.collection_name == name
        for a in client.get_aliases().aliases
    ):
        raise ValueError("Active build mismatch")
    path = cfg.root / (name + ".fts")
    temp = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
    db = sqlite3.connect(temp)
    try:
        db.execute(
            "CREATE VIRTUAL TABLE passages USING fts5(text,id UNINDEXED,book UNINDEXED,chapter UNINDEXED,pos UNINDEXED,tokenize='porter unicode61')"
        )
        offset = None
        count = 0
        while True:
            points, offset = client.scroll(
                name, limit=256, offset=offset, with_payload=True, with_vectors=False
            )
            for point in points:
                c = point.payload
                _check_record(c, sources[c["source_id"]], version)
                db.execute(
                    "INSERT INTO passages VALUES(?,?,?,?,?)",
                    (
                        c["original_text"],
                        str(point.id),
                        c["book_id"],
                        c["chapter_number"],
                        c["start"],
                    ),
                )
                count += 1
            if offset is None:
                break
        if not count or count != client.count(name, exact=True).count:
            raise ValueError("Incomplete lexical supplement")
        db.commit()
    finally:
        db.close()
        client.close()
    temp.replace(path)
    print(path, count)


if __name__ == "__main__":
    main()
