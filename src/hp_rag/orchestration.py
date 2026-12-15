"""A bounded StateGraph. The checkpointer serializes plain data only."""

import logging
import time
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ValidationError

from .context import answer_limit, optimize, public
from .conversation import SCHEMA, recent
from .gemini import GeminiDisabledError, QuotaError
from .generation import Answer, abstain, assess, citations, generate, verify_answer
from .query import Query, analyze
from .retrieval import rerank, retrieve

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
    verified: bool
    references: list
    missing: list
    follow_up: str
    retry_count: int
    revision_ids: list[str]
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


class Limit(RuntimeError):
    pass


class CitationError(ValueError):
    pass


def failure_message(stage, exc):
    if isinstance(exc, (GeminiDisabledError, Limit)):
        reason = str(exc)
    elif isinstance(exc, QuotaError):
        reason = "API request quota reached. Check your provider quota and local limits."
    elif isinstance(exc, CitationError):
        reason = "The generated citations could not be matched to the retrieved passages."
    elif isinstance(exc, ValidationError):
        reason = "The response did not match the required format. Please retry."
    elif isinstance(exc, (ConnectionError, TimeoutError)):
        reason = "A service request failed or timed out. Please retry."
    else:
        reason = "Data validation failed."
    return f"Could not complete the {stage} step. {reason}"


class Bridge(BaseModel):
    supported: bool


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

        def analysis(s):
            history = recent(llm, cfg, s.get("history", []))
            a = analyze(llm, s["original_query"], history, chapters)
            return dict(
                history=history,
                analysis=a.model_dump(),
                active=[q.model_dump() for q in a.retrieval_queries],
                filters={q.query_id: q.filters.model_dump() for q in a.retrieval_queries},
            )

        def route(s):
            if s["active"]:
                return dict(next="retrieve")
            a = s["analysis"]
            msg = a["clarification_question"] or (
                "Hello! What would you like to know about the seven novels?"
                if a["domain"] == "conversational"
                else "I can help with questions about the seven Harry Potter novels."
            )
            return dict(
                next="finish",
                answer=Answer(
                    answer=msg, citations=[], insufficient_evidence=a["action"] == "clarify"
                ).model_dump(),
            )

        def queries(s):
            return [Query.model_validate(q) for q in s["active"]]

        def search(s):
            qs = queries(s)
            self.charge(len(qs))

            def run_search():
                return retrieve(client, name, qs, model, cfg.concurrency)

            new, timing = session.retrieve(name, qs, run_search) if session else run_search()
            combined = dict(s["candidates"])
            for cid, item in new.items():
                if cid in combined:
                    item["matches"] = {**combined[cid]["matches"], **item["matches"]}
                combined[cid] = item
            return dict(candidates=combined, hops=s["hops"] + 1, timings={**s["timings"], **timing})

        def rank(s):
            self.charge(1)
            qs = queries(s)
            current = rerank(s["candidates"], qs, session or ranker)
            for cid, item in s["selected"].items():
                if cid in current:
                    current[cid]["matches"].update(item["matches"])
                else:
                    current[cid] = item
            return dict(selected=current, candidates=s["candidates"])

        def context(s):
            return dict(
                context=optimize(store, s["selected"], s["original_query"], s["history"], llm, cfg)
            )

        def evaluate(s):
            verdict = assess(llm, s["original_query"], s["context"])
            covered = {q for r in s["context"] for q in r["matches"]}
            missing = [
                q
                for i, q in enumerate(s["filters"])
                if q not in covered
                and not any(
                    f"retry-{attempt}-{i}" in covered for attempt in range(1, s["retry_count"] + 1)
                )
            ]
            if verdict.supported and not missing and s["context"]:
                return dict(next="generate", missing=[])
            follow = verdict.follow_up
            if follow and verdict.basis_ids:
                basis = [e for e in s["context"] if e["id"] in verdict.basis_ids]
                if {e["id"] for e in basis} != set(verdict.basis_ids) or not llm.ask(
                    "Do the passages directly establish the intermediate fact required by this next question?",
                    dict(question=follow, passages=public(basis)),
                    Bridge,
                ).supported:
                    follow = None
            elif follow:
                # Unsupported new entities must not enter an ungrounded correction.
                import re

                def terms(txt):
                    return set(re.findall(r"\b[A-Z][a-z]+\b", txt))

                if (
                    terms(follow)
                    - terms(s["analysis"]["standalone_query"])
                    - {"Who", "Where", "What", "Why", "When", "How", "Which"}
                ):
                    follow = None
            # Compare the actual queries after applying the scope guard. Distinct
            # rejected suggestions can both produce the same fallback search.
            if (
                not missing
                and s["context"]
                and 0 < s["retry_count"] < cfg.retries
                and s["hops"] < cfg.hops
                and [q["query"] for q in s["active"]] == correction_texts(s, follow)
            ):
                verdict = assess(llm, s["original_query"], s["context"], recheck=True)
                if verdict.supported:
                    # The recheck completed assessment of the same search. Keep
                    # the remaining correction for a draft that fails verification.
                    return dict(next="generate", missing=[])
                return dict(
                    next="finish",
                    missing=verdict.missing,
                    retry_count=s["retry_count"] + 1,
                    answer=abstain().model_dump(),
                )
            return dict(next="correct", missing=verdict.missing + missing, follow_up=follow or "")

        def correction_texts(s, follow):
            return [
                follow or q["query"] + " Find direct textual evidence for the requested fact."
                for q in s["analysis"]["retrieval_queries"]
            ]

        def answer_evidence(s):
            ids = s["revision_ids"]
            return [e for e in s["context"] if e["id"] in ids] if ids else s["context"]

        def respond(s):
            a = generate(
                llm,
                s["original_query"],
                s["history"],
                answer_evidence(s),
                limit=answer_limit(cfg, s["original_query"]),
                revision_window=cfg.context_window if s["revision_ids"] else None,
            )
            return dict(answer=a.model_dump())

        def verify(s):
            a = Answer.model_validate(s["answer"])
            evidence = answer_evidence(s)
            refs = citations(a, evidence)
            if (
                not refs
                and not a.insufficient_evidence
                and (s["retry_count"] >= cfg.retries or s["hops"] >= cfg.hops)
            ):
                raise CitationError()
            cited = [r for r in evidence if r["id"] in a.citations]
            if refs and verify_answer(llm, s["original_query"], cited, a):
                return dict(verified=True, references=refs, next="finish")
            if refs and not s["revision_ids"] and s["retry_count"] < cfg.retries:
                log.info("Draft failed verification. Retrying with only the cited passages.")
                return dict(
                    next="generate",
                    retry_count=s["retry_count"] + 1,
                    revision_ids=[r["id"] for r in cited],
                    answer=abstain().model_dump(),
                    references=[],
                    verified=False,
                )
            return dict(
                verified=False,
                references=[],
                next="correct",
                missing=["Unverified answer"],
                follow_up="",
                answer=abstain().model_dump(),
            )

        def correct(s):
            if s["retry_count"] >= cfg.retries or s["hops"] >= cfg.hops:
                return dict(next="finish", answer=abstain().model_dump())
            new = []
            texts = correction_texts(s, s["follow_up"])
            for i, base in enumerate(s["analysis"]["retrieval_queries"]):
                q = Query.model_validate(base)
                q.query_id = f"retry-{s['retry_count'] + 1}-{i}"
                q.query = texts[i]
                new.append(q.model_dump())
            return dict(
                active=new, retry_count=s["retry_count"] + 1, revision_ids=[], next="retrieve"
            )

        def finish(s):
            a = s.get("answer") or abstain().model_dump()
            if not s["failure"] and s.get("active") and not s["verified"]:
                a = abstain().model_dump()
            history = s.get("history", [])
            if not s["failure"]:
                history = history + [dict(user=s["original_query"], assistant=a["answer"])]
            return dict(
                answer=a,
                history=history,
                calls=self.calls,
                tokens=self.tokens,
                trace=s["trace"] + ["finish"],
            )

        def wrap(label, fn):
            def invoke(s):
                started = time.perf_counter()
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
                times = result.get("timings", s["timings"]).copy()
                times[label] = times.get(label, 0) + time.perf_counter() - started
                return dict(result, trace=s["trace"] + [label], timings=times)

            return invoke

        graph = StateGraph(State)
        nodes = dict(
            analyze=analysis,
            route=route,
            retrieve=search,
            rerank=rank,
            optimize=context,
            assess=evaluate,
            generate=respond,
            verify=verify,
            correct=correct,
        )
        fixed = dict(
            analyze="route",
            retrieve="rerank",
            rerank="optimize",
            optimize="assess",
            generate="verify",
        )
        graph.add_edge(START, "analyze")
        for key, fn in nodes.items():
            graph.add_node(key, wrap(key, fn))
            graph.add_conditional_edges(
                key, lambda s, k=key: "finish" if s.get("failure") else fixed.get(k, s.get("next"))
            )
        graph.add_node("finish", finish)
        graph.add_edge("finish", END)
        self.graph = graph.compile(checkpointer=checkpoint or InMemorySaver())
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

    def run(self, text, thread, history=None):
        config = {"configurable": {"thread_id": thread}, "recursion_limit": 48}
        prev = self.graph.get_state(config).values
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
                    revision_ids=[],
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
                    failure="",
                    failure_stage="",
                    next="",
                    follow_up="",
                ),
                config,
            )
        finally:
            self.llm.guard = None
