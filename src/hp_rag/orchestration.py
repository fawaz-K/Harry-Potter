"""A bounded StateGraph. The checkpointer serializes plain data only."""

import logging
import time
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from .chat import Cache
from .context import public
from .conversation import SCHEMA
from .gemini import GeminiDisabledError, QuotaError
from .generation import Answer, abstain
from .performance import lease, pressure, record, stage_name, stats
from .providers import LocalError, Providers
from .tracing import current

log = logging.getLogger(__name__)


class State(TypedDict, total=False):
    original_query: str
    history: list
    analysis: dict
    active: list
    filters: dict
    candidates: dict
    selected: dict
    context: list
    answer: dict
    claims: list
    partial: bool
    verified: bool
    references: list
    missing: list
    retry_count: int
    hops: int
    calls: int
    tokens: int
    trace: list
    next: str
    schema_version: int
    corpus: str
    failure: str
    failure_stage: str
    timings: dict
    intents: dict
    complex_path: bool
    part_context: dict
    assessments: dict
    accepted: list
    diagnostics: list


class Limit(RuntimeError):
    pass


def failure_message(stage, exc):
    if isinstance(exc, (GeminiDisabledError, Limit, LocalError)):
        reason = str(exc)
    elif isinstance(exc, QuotaError):
        reason = "API request quota reached. Check your provider quota and local limits."
    elif isinstance(exc, ValidationError):
        reason = "The response did not match the required format. Please retry."
    elif isinstance(exc, (ConnectionError, TimeoutError)):
        reason = "A service request failed or timed out. Please retry."
    else:
        reason = "Data validation failed."
    return f"Could not complete the {stage} step. {reason}"


class Assistant:
    def __init__(
        self,
        cfg,
        chapters,
        name,
        client,
        store,
        model,
        llm,
        ranker,
        checkpoint=None,
        *,
        session=None,
    ):
        self.cfg = cfg
        self.llm = llm
        self.session = session
        self.vector_name = vector_name = None
        from .migration import search_collection

        vector_name = search_collection(client, cfg, name)
        self.vector_name = vector_name
        auxiliary = None
        if cfg.raptor_enabled or cfg.graph_enabled:
            from .routing import Auxiliary

            auxiliary = Auxiliary(cfg, llm, name)
            reasons = auxiliary.indexes.reasons
            if trace := current.get():
                trace.unavailable = reasons
            if cfg.strategy == "auto":
                unavailable = [k for k, v in auxiliary.indexes.ids.items() if not v]
                if unavailable:
                    log.warning("Skipping automatic branches: %s", reasons)
                    cfg = cfg.model_copy(update={k + "_enabled": False for k in unavailable})
                    auxiliary.cfg = cfg
            elif not all(auxiliary.indexes.ids.values()):
                missing = next(k for k, v in auxiliary.indexes.ids.items() if not v)
                raise ValueError(
                    f"No compatible {missing} index. Run hp-rag index {missing}. "
                    f"Reason: {reasons[missing]}"
                )

        self.exclusive = cfg.gpu_policy == "exclusive" and cfg.release_models
        if (
            session
            and cfg.persistent_cache
            and cfg.performance_profile != "benchmark"
            and isinstance(llm, Providers)
        ):
            session.disk = Cache(cfg)

        def finish(s):
            trace = current.get()
            if trace and not s["failure"]:
                trace.start("finish")
            a = s.get("answer") or abstain().model_dump()
            if not s["failure"] and s.get("active") and not s["verified"]:
                a = abstain().model_dump()
            history = s.get("history", [])
            if not s["failure"]:
                history = history + [dict(user=s["original_query"], assistant=a["answer"])]
                if trace:
                    trace.stop(
                        "finish",
                        verified=s["verified"],
                        sources=s["references"],
                        insufficient_evidence=a["insufficient_evidence"],
                    )
            return dict(
                answer=a,
                history=history,
                calls=self.calls,
                tokens=self.tokens,
                trace=s["trace"] + ["finish"],
            )

        def wrap(label, fn):
            def invoke(s):
                trace = current.get()
                if trace:
                    trace.begin_stage(label, s, cfg)
                started = time.perf_counter()
                stage_token = stage_name.set(label)
                before_calls = (stats.get() or {}).get("llm_calls", 0)
                try:
                    self.charge(0)
                    if session:
                        log.info("Running %s", label)
                        session.wait(label)
                    result = fn(s)
                    self.charge(0)
                except (
                    GeminiDisabledError,
                    QuotaError,
                    Limit,
                    TimeoutError,
                    ValueError,
                    ConnectionError,
                ) as exc:
                    result = dict(
                        next="finish",
                        failure=type(exc).__name__,
                        failure_stage=label,
                        answer=Answer(
                            answer=failure_message(label, exc),
                            citations=[],
                            insufficient_evidence=False,
                        ).model_dump(),
                        verified=False,
                        references=[],
                    )
                finally:
                    stage_name.reset(stage_token)
                if trace:
                    trace.end_stage(label, result, s, cfg, llm)
                times = result.get("timings", s["timings"]).copy()
                times[label] = times.get(label, 0) + time.perf_counter() - started
                perf = stats.get()
                if perf is not None:
                    perf.setdefault("stages", []).append(dict(
                        stage=label, seconds=time.perf_counter() - started,
                        llm_calls=perf.get("llm_calls", 0) - before_calls,
                        passage_ids=list(result.get("candidates", {}).keys())
                        if label == "retrieve" else
                        [r["id"] for r in result.get("context", [])] if label == "optimize" else [],
                        missing=result.get("missing", []),
                        assessments=result.get("assessments", {}),
                        failure=result.get("failure", ""),
                    ))
                return dict(result, trace=s["trace"] + [label], timings=times)

            return invoke

        from .optimized import build_nodes

        nodes, fixed, finalize = build_nodes(
            cfg, chapters, name, client, store, model, llm, ranker, auxiliary, self
        )
        graph = StateGraph(State)
        graph.add_edge(START, "analyze")
        for key, fn in nodes.items():
            graph.add_node(key, wrap(key, fn))
            graph.add_conditional_edges(
                key, lambda s, k=key: "finish" if s.get("failure") else fixed.get(k, s.get("next"))
            )
        def finish_optimized(s):
            updates = finalize(s)
            if updates:
                s = dict(s, **updates)
            return dict(finish(s), **(updates or {}))

        graph.add_node("finish", finish_optimized)
        graph.add_edge("finish", END)
        # Evaluation supplies independent history per row. Keeping every
        # intermediate candidate list for all prior questions wastes RAM.
        self.stateless = checkpoint is None and cfg.workload == "evaluation"
        self.graph = graph.compile(
            checkpointer=None if self.stateless else checkpoint or InMemorySaver()
        )
        self.name = name

    def charge(self, tools, tokens=0):
        self.calls += tools
        self.tokens += tokens
        if self.calls > self.cfg.tool_calls:
            raise Limit("Tool call limit reached for this question.")
        if self.tokens > self.cfg.token_limit:
            raise Limit("Token limit reached for this question.")
        if time.monotonic() > self.deadline:
            raise Limit("Time limit reached for this question.")

    def ask(self, question, thread=None, *, include_evidence=False):
        """Public text interface. Only release evidence for verified citations."""
        import uuid

        thread = thread or str(uuid.uuid4())
        state = self.run(question, thread)
        result = dict(
            thread=thread,
            **state["answer"],
            sources=state["references"],
            verified=state["verified"],
            partial=state.get("partial", False),
            failure=state["failure"],
            failure_stage=state["failure_stage"],
            performance=state["performance"],
        )
        if include_evidence:
            ids = {r["id"] for r in state["references"]}
            result["evidence"] = public([r for r in state["context"] if r["id"] in ids])
        return result

    def run(self, text, thread, history=None):
        token = stats.set(dict(profile=self.cfg.performance_profile))
        try:
            with lease(self.cfg):
                self.exclusive = (
                    self.cfg.release_models and self.cfg.gpu_policy == "exclusive"
                ) or pressure(self.cfg)
                state = self._run(text, thread, history)

                def branches(rows):
                    return sorted(
                        {
                            kind
                            for row in rows
                            for match in row["matches"].values()
                            for kind in match.get("ranks", {"hybrid": 1})
                        }
                    )

                refs = {r["id"] for r in state["references"]}
                record(
                    selected=branches(state["selected"].values()),
                    cited=branches(
                        a
                        for r in state["context"]
                        if r["id"] in refs
                        for a in r.get("anchors", {}).values()
                    ),
                )
                pressure(self.cfg)
                state["performance"] = stats.get()
                return state
        finally:
            stats.reset(token)

    def _run(self, text, thread, history):
        config = {"configurable": {"thread_id": thread}, "recursion_limit": 48}
        prev = {} if self.stateless else self.graph.get_state(config).values
        if prev and (prev.get("schema_version") != SCHEMA or prev.get("corpus") != self.name):
            raise ValueError("Incompatible thread. Use new or reset.")
        self.deadline = time.monotonic() + self.cfg.seconds
        self.tokens = self.calls = 0
        if self.session:
            self.session.begin()
        self.llm.guard = lambda tokens: self.charge(1, tokens)
        try:
            return self.graph.invoke(
                dict(
                    original_query=text,
                    trace=[],
                    timings={},
                    retry_count=0,
                    hops=0,
                    history=history if history is not None else prev.get("history", []),
                    corpus=self.name,
                    schema_version=SCHEMA,
                    active=[],
                    analysis={},
                    filters={},
                    context=[],
                    candidates={},
                    selected={},
                    verified=False,
                    references=[],
                    missing=[],
                    answer={},
                    claims=[],
                    partial=False,
                    failure="",
                    failure_stage="",
                    next="",
                ),
                config,
            )
        finally:
            self.llm.guard = None
