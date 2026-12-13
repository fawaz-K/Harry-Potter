"""Interactive-only work reuse. Evaluation always uses a fresh search."""

import logging
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from .config import digest

log = logging.getLogger(__name__)


class ChatSession:
    """Overlap local loading with analysis and reuse exact work inside a turn."""

    def __init__(self, model, ranker, preload=False):
        self.model = model
        self.ranker = ranker
        self.preload = preload
        self.loading = {}
        self.searches = {}
        self.scores_by_batch = {}

    def begin(self):
        # Always run a fresh search on factual follow-ups, even on the same thread.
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
        key = digest([name, [q.model_dump(exclude={"query_id"}) for q in queries]])
        ids = [q.query_id for q in queries]
        if key not in self.searches:
            hits, timings = run()
            # Save the native hits before reranking attaches scores and provenance.
            self.searches[key] = (ids, deepcopy(hits))
            return hits, timings
        old_ids, saved = self.searches[key]
        mapping = dict(zip(old_ids, ids, strict=True))
        hits = deepcopy(saved)
        for item in hits.values():
            item["matches"] = {mapping[q]: m for q, m in item["matches"].items()}
        log.info("Reused identical search within this question")
        return hits, dict.fromkeys(ids, 0.0)

    def scores(self, pairs):
        # Hash the ordered question and passage pairs.
        key = digest(pairs)
        if key not in self.scores_by_batch:
            self.scores_by_batch[key] = self.ranker.scores(pairs)
        else:
            log.info("Reused identical reranking within this question")
        return self.scores_by_batch[key]
