"""Optional per-invocation telemetry. Never serialize LangGraph state or model prompts."""

from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from time import perf_counter

from pydantic_core import from_json

current = ContextVar("workflow", default=None)
STAGES = (
    "question",
    "analyze",
    "route",
    "retrieve",
    "encode",
    "hybrid",
    "raptor",
    "graph",
    "aggregate",
    "rerank",
    "optimize",
    "assess",
    "generate",
    "verify",
    "correct",
    "finish",
)


def passages(items, query=None, kind=None):
    rows = []
    for item in items.values():
        c = item["child"]
        for qid, m in item["matches"].items():
            if query and qid != query:
                continue
            if kind and kind not in m.get("ranks", {}):
                continue
            rows.append(
                dict(
                    query=qid,
                    id=c["child_id"],
                    source_id=c["source_id"],
                    start=c["start"],
                    end=c["end"],
                    book=c["book_id"],
                    chapter=c["chapter_number"],
                    title=c["chapter_title"],
                    excerpt=c["original_text"][:280],
                    **{
                        k: m[k]
                        for k in ("rrf", "maxsim", "score", "rank", "rerank", "fusion", "ranks")
                        if k in m
                    },
                )
            )
    return rows


def origins(index, hits):
    records = []
    for cid, key in hits:
        row = {"source": index["leaves"][cid]["source_id"]}
        if key in index["nodes"]:
            node = index["nodes"][key]
            row.update({k: node[k] for k in ("level", "summary", "community") if k in node})
        elif key in index.get("edges", {}):
            e = index["edges"][key]
            row.update(
                source_entity=index["entities"][e["a"]]["names"],
                relation=e["relation"],
                target_entity=index["entities"][e["b"]]["names"],
                quote=e["quote"],
            )
        elif key in index.get("entities", {}):
            row.update(entity=index["entities"][key]["names"])
        records.append(row)
    return records


class Trace:
    def __init__(self, request_id, conversation_id, emit, provider, model):
        self.ids = dict(request_id=request_id, conversation_id=conversation_id)
        self.emit = emit
        self.profile = dict(provider=provider, model=model)
        self.starts = {}
        self.elapsed = defaultdict(float)
        self.strategies = set()
        self.seen = set()
        self.first = None
        self.prompt_tokens = None
        self.passages = 0
        self.buffer = self.draft = ""

    @contextmanager
    def bind(self):
        token = current.set(self)
        try:
            yield
        finally:
            current.reset(token)

    def event(self, node, event, status, metadata, seconds=0):
        self.emit(
            dict(
                **self.ids,
                stage=node,
                event=event,
                status=status,
                timestamp=datetime.now(UTC).isoformat(),
                duration=seconds,
                metadata=metadata,
            )
        )

    def start(self, node, **metadata):
        self.starts[node] = perf_counter()
        self.seen.add(node)
        if node == "generate":
            self.buffer = self.draft = ""
            metadata.update(self.profile)
        self.event(
            node, "pipeline_started" if node == "pipeline" else "stage_started", "running", metadata
        )

    def stop(self, node, failed=False, **metadata):
        seconds = perf_counter() - self.starts.pop(node)
        self.elapsed[node] += seconds
        status = "failed" if failed else "completed"
        prefix = "pipeline" if node == "pipeline" else "stage"
        self.event(node, f"{prefix}_{status}", status, metadata, seconds)

    def skip(self, node, reason):
        self.seen.add(node)
        self.event(node, "stage_skipped", "skipped", dict(reason=reason))

    def begin_stage(self, label, state, cfg):
        data = {}
        if label == "analyze":
            data["question"] = state["original_query"]
        if label == "retrieve":
            from .routing import planned_routes, strategies

            routes = {
                q["query_id"]: (
                    planned_routes(cfg, state.get("intents", {}).get(q["query_id"]))
                    if cfg.pipeline_mode == "optimized"
                    else strategies(
                        cfg,
                        state["analysis"]["standalone_query"] + " " + q["query"],
                        retry=q["query_id"].startswith("retry-"),
                    )
                )
                for q in state["active"]
            }
            self.routes = {kind for kinds in routes.values() for kind in kinds}
            data.update(routes=routes, round=state["hops"] + 1)
            for kind in ("raptor", "graph"):
                if kind not in self.routes:
                    self.skip(
                        kind,
                        "Disabled"
                        if not getattr(cfg, kind + "_enabled")
                        else "No matching routing cue",
                    )
        if label == "optimize":
            self.prompt_tokens = None
        if label == "rerank":
            data["before"] = len(state["candidates"])
        if label == "generate":
            data.update(revision=bool(state["revision_ids"]))
        self.start(label, **data)

    def end_stage(self, label, result, state, cfg, llm):
        if result.get("failure"):
            self.stop(label, failed=True, error=result["answer"]["answer"])
            return
        data = {}
        if label == "analyze":
            data.update(result["analysis"])
        elif label == "route":
            data.update(
                mode=cfg.strategy,
                next=result["next"],
                description=(
                    "All enabled searches"
                    if cfg.strategy == "enabled"
                    else "Hybrid with enabled summary and relationship searches selected per query."
                ),
            )
        elif label == "rerank":
            data.update(after=len(result["selected"]), candidates=passages(result["selected"]))
        elif label == "optimize":
            from .context import public

            data.update(
                prompt_tokens=self.prompt_tokens,
                window=cfg.context_window,
                passages=public(result["context"]),
            )
        elif label in ("assess", "verify", "correct"):
            from .performance import stats

            perf = stats.get() or {}
            if label == "assess":
                data.update(
                    per_claim=bool(perf.get("claim_verification")),
                    fast_path=bool(perf.get("assess_skipped") and not state["retry_count"]),
                    cached=bool(perf.get("assessment_hits")),
                    assessments=result.get("assessments", {}),
                    missing=result.get("missing", []),
                )
            if label == "verify":
                data.update(cached=bool(perf.get("answer_hits")))
            data.update(next=result["next"])
            if label == "verify":
                data.update(
                    verified=result.get("verified", bool(result.get("accepted"))),
                    partial=result.get("partial", bool(result.get("missing"))),
                    missing=result.get("missing", []),
                    rejections=perf.get("rejections", []),
                )
                if perf.get("claim_verification"):
                    data.update(
                        proposed=perf.get("claims_proposed", 0),
                        supported=perf.get("claims_supported", 0),
                        missing=result.get("missing", []),
                    )
            if label == "correct":
                data.update(queries=result.get("active", []))
        elif label == "generate":
            events = getattr(getattr(llm, "pool", {}).get(self.profile["provider"]), "events", [])
            if events and events[-1]["schema"] == "Answer":
                data.update(output_tokens=events[-1]["outputs"], first_content=events[-1]["first"])
            data.update(first_answer_token=self.first)
        self.stop(label, **data)

    def token(self, piece):
        # Ollama streams a JSON object. Only expose decoded text in its answer field.
        self.buffer += piece
        try:
            data = from_json(self.buffer, allow_partial="trailing-strings")
        except ValueError:
            return
        text = data.get("answer") if isinstance(data, dict) else None
        if not isinstance(text, str) or text == self.draft:
            return
        if self.first is None and text:
            self.first = perf_counter() - self.starts["generate"]
        self.draft = text
        self.event(
            "generate",
            "answer_token",
            "running",
            dict(draft=text),
            perf_counter() - self.starts["generate"],
        )

    def reset_draft(self):
        self.buffer = self.draft = ""
        self.event("generate", "answer_token", "running", dict(draft=""))

    def finish(self, result):
        failed = bool(result.get("failure"))
        for node in reversed(list(self.starts)):
            if node != "pipeline":
                self.stop(node, failed=True, error=result["answer"])
        for node in STAGES:
            if node not in self.seen:
                self.skip(
                    node, "Stopped after an error" if failed else "Not required on this route"
                )
        summary = dict(
            **self.profile,
            strategies=sorted(self.strategies),
            performance=result.get("performance", {}),
            passages=self.passages,
            first_token=self.first,
            **{k: self.elapsed.get(k) for k in ("retrieve", "rerank", "generate")},
        )
        self.stop("pipeline", failed, result=result, summary=summary)


@contextmanager
def stage(name, **metadata):
    trace = current.get()
    details = {}
    if trace:
        trace.start(name, **metadata)
    try:
        yield details
    except Exception:
        if trace:
            trace.stop(name, failed=True)
        raise
    if trace:
        trace.stop(name, **details)
