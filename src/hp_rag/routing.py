"""Rank fusion over original child IDs. Generated material never enters the context."""

import logging
import re
from threading import Lock

from . import graph, raptor
from .indexes import active_id, read
from .tracing import current, origins, passages, stage

log = logging.getLogger(__name__)

BROAD = re.compile(
    r"\b(?:affect\w*|impact\w*|influenc\w*|t?ell me about|summari[sz]\w*|summary|overview|theme\w*|motif\w*|throughout|across|develop\w*|change\w*|evol\w*|contrast\w*|compar\w*|arc|series|whole|books|opening[s]?)\b",
    re.I,
)
LINKS = re.compile(
    r"\b(?:relat\w*|connect\w*|link\w*|between|friend\w*|family|sister|brother|father|mother|son|daughter|parent\w*|cousin\w*|owner\w*|own\w*|member\w*|teach\w*|taught|allies|ally|conflict\w*|community|employ\w*|work\w* for|associated|participat\w*|who .+ and (?:what|where|who|how)|whose|who (?:is|was|were))\b",
    re.I,
)


def planned_routes(cfg, intent):
    """Honor explicit dashboard modes; automatic mode follows the query intent."""
    kinds = ["hybrid"]
    if cfg.strategy == "enabled":
        kinds.extend(kind for kind in ("raptor", "graph") if getattr(cfg, kind + "_enabled"))
    elif intent in ("summary", "theme") and cfg.raptor_enabled:
        kinds.append("raptor")
    elif intent == "multihop" and cfg.graph_enabled:
        kinds.append("graph")
    return kinds


def strategies(cfg, text, *, retry=False):
    kinds = ["hybrid"]
    if (
        cfg.strategy == "auto"
        and cfg.adaptive
        and not retry
        and not BROAD.search(text)
        and re.match(r"^who (?:teaches|taught|owns|owned)\b", text.strip(), re.I)
        and not re.search(r"\b(and|between|why|how)\b", text, re.I)
    ):
        return kinds
    if cfg.raptor_enabled and (cfg.strategy == "enabled" or BROAD.search(text)):
        kinds.append("raptor")
    if cfg.graph_enabled and (cfg.strategy == "enabled" or LINKS.search(text)):
        kinds.append("graph")
    return kinds


class Snapshots(dict):
    def __init__(self, cfg, llm, name):
        super().__init__()
        self.cfg, self.llm, self.name = cfg, llm, name
        self.lock = Lock()
        self.ids = {}
        self.reasons = {}
        for kind in ("raptor", "graph"):
            if not getattr(cfg, kind + "_enabled"):
                continue
            try:
                self.ids[kind] = active_id(cfg, llm, kind, name)
                if not self.ids[kind]:
                    self.reasons[kind] = "No published index matches these settings"
            except (ConnectionError, RuntimeError, ValueError) as exc:
                log.warning("Skipping unavailable %s index (%s)", kind, type(exc).__name__)
                self.ids[kind] = None
                self.reasons[kind] = str(exc)

    def __missing__(self, kind):
        with self.lock:
            if kind not in self:
                snapshot = read(self.cfg, self.llm, kind, self.name)
                if snapshot["_snapshot"] != self.ids[kind]:
                    raise ValueError("Index changed during search. Retry with a new session.")
                # Build shared lookup structures once before publishing to pool threads.
                if kind == "raptor":
                    raptor.prepare(snapshot)
                else:
                    snapshot["_lookup"] = graph.prepare(snapshot)
                self[kind] = snapshot
            return self.get(kind)


class Auxiliary:
    def __init__(self, cfg, llm, name):
        self.cfg = cfg
        self.indexes = Snapshots(cfg, llm, name)
        self.planned = None

    def routes(self, q, question):
        if self.planned is not None:
            kind = self.planned.get(q.query_id)
            kinds = kind if isinstance(kind, list) else [kind]
            return ["hybrid"] + [
                k for k in ("raptor", "graph") if k in kinds and getattr(self.cfg, k + "_enabled")
            ]
        return strategies(self.cfg, question + " " + q.query, retry=q.query_id.startswith("retry-"))

    def lookup(self, kind, q, vector):
        from .performance import timed

        search = raptor.search if kind == "raptor" else graph.search
        with timed(kind + "_lookup_s"):
            return search(self.indexes[kind], q, vector, self.cfg)

    def fuse(self, results, q, vector, question, lookups=None):
        kinds = self.routes(q, question)
        log.info("Retrieval %s: %s", q.query_id, kinds)
        if len(kinds) == 1:
            return
        matches = {}
        for cid, item in results.items():
            if q.query_id in item["matches"]:
                m = item["matches"][q.query_id]
                m.update(ranks={"hybrid": m["rank"]}, via={})
                matches[cid] = m
        for kind in kinds[1:]:
            index = self.indexes[kind]
            with stage(kind, query=q.query, sample_per_book=self.cfg.index_sample) as info:
                hits = []
                seen = set()
                rows = (
                    lookups[q.query_id, kind].result() if lookups else self.lookup(kind, q, vector)
                )
                for cid, origin in rows:
                    if cid in seen:
                        continue
                    seen.add(cid)
                    hits.append((cid, origin))
                    child = index["leaves"][cid]
                    item = results.setdefault(cid, dict(child=child, matches={}))
                    if item["child"] != child:
                        raise ValueError("Conflicting source records")
                    m = item["matches"].setdefault(q.query_id, dict(ranks={}, via={}))
                    m["ranks"][kind] = len(seen)
                    m["via"][kind] = origin
                    matches[cid] = m
                    if len(seen) >= self.cfg.auxiliary_k:
                        break
                if current.get():
                    info.update(
                        origins=origins(index, hits), candidates=passages(results, q.query_id, kind)
                    )
        for m in matches.values():
            m["fusion"] = sum(1 / (60 + r) for r in m["ranks"].values())
        for i, m in enumerate(sorted(matches.values(), key=lambda m: -m["fusion"]), 1):
            m["rank"] = i
