"""Interactive-only work reuse. Evaluation always uses a fresh search."""

import json
import logging
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from .config import digest
from .performance import add

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def pipeline_version():
    """Invalidate interactive results when prompts or pipeline implementation change."""
    return digest(
        {file.name: file.read_text(encoding="utf-8") for file in Path(__file__).parent.glob("*.py")}
    )


class Cache:
    """Local, bounded exact work. Treat damaged records as misses."""

    def __init__(self, cfg):
        self.path = cfg.root / "interactive.sqlite"
        self.limit = cfg.cache_limit
        self.budgets = {"score": cfg.score_cache_mb * 2**20, "result": cfg.result_cache_mb * 2**20}
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "CREATE TABLE IF NOT EXISTS cache(k TEXT PRIMARY KEY,body TEXT,checksum TEXT)"
            )
            if "bucket" not in {r[1] for r in db.execute("PRAGMA table_info(cache)")}:
                db.execute("ALTER TABLE cache ADD COLUMN bucket TEXT DEFAULT 'result'")
                db.execute("ALTER TABLE cache ADD COLUMN bytes INTEGER DEFAULT 0")
                db.execute("ALTER TABLE cache ADD COLUMN touched INTEGER DEFAULT 0")
                db.execute("UPDATE cache SET bytes=length(CAST(body AS BLOB))+128,touched=rowid")
                db.execute("CREATE INDEX IF NOT EXISTS cache_age ON cache(bucket,touched,bytes)")
            db.execute("CREATE INDEX IF NOT EXISTS cache_recent ON cache(touched)")
            self.trim(db)

    def trim(self, db):
        for bucket, budget in self.budgets.items():
            used = db.execute(
                "SELECT coalesce(sum(bytes),0) FROM cache WHERE bucket=?", (bucket,)
            ).fetchone()[0]
            if used > budget:
                db.execute(
                    """DELETE FROM cache WHERE rowid IN (SELECT id FROM (
                SELECT rowid id,sum(bytes) OVER(ORDER BY touched DESC,rowid DESC) total FROM cache WHERE bucket=?
                ) WHERE total>?)""",
                    (bucket, budget),
                )
        db.execute(
            """DELETE FROM cache WHERE rowid IN (SELECT rowid FROM cache
            ORDER BY touched DESC,rowid DESC LIMIT -1 OFFSET ?)""",
            (self.limit,),
        )

    def read(self, keys):
        found = {}
        with closing(sqlite3.connect(self.path)) as db, db:
            for key in keys:
                row = db.execute("SELECT body,checksum FROM cache WHERE k=?", (key,)).fetchone()
                if row and digest([key, row[0]]) == row[1]:
                    found[key] = json.loads(row[0])
                    db.execute("UPDATE cache SET touched=? WHERE k=?", (time.time_ns(), key))
        return found

    def write(self, values, bucket="result"):
        with closing(sqlite3.connect(self.path)) as db, db:
            for k, v in values.items():
                body = json.dumps(v, allow_nan=False, ensure_ascii=False)
                size = len(body.encode("utf-8")) + 128
                if size <= self.budgets[bucket]:
                    db.execute(
                        "INSERT OR REPLACE INTO cache VALUES(?,?,?,?,?,?)",
                        (k, body, digest([k, body]), bucket, size, time.time_ns()),
                    )
            self.trim(db)


class ChatSession:
    """Overlap local loading with analysis and reuse exact work inside a turn."""

    def __init__(self, model, ranker, preload=False):
        self.model = model
        self.ranker = ranker
        self.preload = preload
        self.loading = {}
        self.searches = {}
        self.scores_by_batch = {}
        self.disk = None
        self.namespace = None

    def cached(self, stage, data, compute):
        if not self.namespace:
            return compute()
        key = digest([self.namespace, stage, data])
        if (value := self.disk.read([key]).get(key)) is not None:
            add(stage + "_hits")
            return value
        value = compute()
        self.disk.write({key: value})
        return value

    def begin(self):
        # The next turn has its own question and history namespace.
        self.namespace = None
        self.searches.clear()
        self.scores_by_batch.clear()
        if self.preload and not self.loading:
            # Loading is sequential to bound RAM. Each adapter is accessed only
            # after its own future completes, avoiding cached_property races.
            worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chat-load")
            self.loading["retrieve"] = worker.submit(self._load_encoder)
            self.loading["rerank"] = worker.submit(getattr, self.ranker, "model")
            worker.shutdown(wait=False)

    def _load_encoder(self):
        _ = self.model.model, self.model.tokenizer

    def wait(self, stage):
        if stage in self.loading:
            self.loading[stage].result()

    def retrieve(self, name, queries, run):
        key = digest(
            [
                name,
                [q.model_dump(exclude={"query_id"}) for q in queries],
                any(q.query_id.startswith("retry-") for q in queries),
            ]
        )
        ids = [q.query_id for q in queries]
        # Placement is decided after unloading the generator. Avoid probing free
        # VRAM while Ollama still owns it and pinning the encoder to CPU.
        disk_key = digest([self.namespace, key]) if self.namespace else None
        if disk_key and key not in self.searches:
            if saved := self.disk.read([disk_key]).get(disk_key):
                self.searches[key] = saved
                add("search_hits")
        if key not in self.searches:
            hits, timings = run()
            # Save the native hits before reranking attaches scores and provenance.
            self.searches[key] = (ids, deepcopy(hits))
            if disk_key and not self.model.cfg.cold_vectors and not self.model.cfg.embed_fp16:
                self.disk.write({disk_key: self.searches[key]})
            return hits, timings
        old_ids, saved = self.searches[key]
        mapping = dict(zip(old_ids, ids, strict=True))
        hits = deepcopy(saved)
        for item in hits.values():
            item["matches"] = {mapping[q]: m for q, m in item["matches"].items()}
        log.info("Reused identical search within this question")
        return hits, dict.fromkeys(ids, 0.0)

    def scores(self, pairs):
        if self.disk:
            c = self.ranker.cfg
            initial = self.ranker.execution
            keys = [
                digest(["pair-v1", c.rerank_model, c.rerank_revision, c.max_length, initial, p])
                for p in pairs
            ]
            found = self.disk.read(set(keys))
            missing = {k: p for k, p in zip(keys, pairs) if k not in found}
            add("pair_hits", len(pairs) - len(missing))
            if missing:
                scores = self.ranker.scores(list(missing.values()))
                if initial != self.ranker.execution:
                    return self.scores(pairs)
                fresh = dict(zip(missing, scores, strict=True))
                self.disk.write(fresh, "score")
                found.update(fresh)
            return [found[k] for k in keys]
        # Hash the ordered question and passage pairs.
        key = digest(pairs)
        if key not in self.scores_by_batch:
            self.scores_by_batch[key] = self.ranker.scores(pairs)
        else:
            log.info("Reused identical reranking within this question")
        return self.scores_by_batch[key]
