"""A bounded StateGraph. The checkpointer serializes plain data only."""

import logging
import time
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ValidationError

from . import claims, facets
from .chat import Cache, pipeline_version
from .config import LOCAL, digest
from .context import answer_limit, optimize, public
from .conversation import SCHEMA, recent
from .gemini import GeminiDisabledError, QuotaError
from .generation import Answer, abstain, assess, citations, generate, verify_answer
from .models import release
from .performance import add, lease, pressure, record, stage_name, stats
from .providers import LocalError, Providers, task
from .query import Query, analyze, character_name
from .retrieval import rerank, retrieve
from .tracing import current, passages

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
    intents: dict
    complex_path: bool
    part_context: dict
    assessments: dict
    accepted: list
    diagnostics: list


class Limit(RuntimeError):
    pass


class CitationError(ValueError):
    pass


def failure_message(stage, exc):
    if isinstance(exc, (GeminiDisabledError, Limit, LocalError)):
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
        self.vector_name = vector_name = None
        from .migration import search_collection

        vector_name = search_collection(client, cfg, name)
        self.vector_name = vector_name
        auxiliary = None
        if cfg.raptor_enabled or cfg.graph_enabled:
            from .routing import Auxiliary

            auxiliary = Auxiliary(cfg, llm, name)
            if cfg.strategy == "auto":
                unavailable = [k for k, v in auxiliary.indexes.ids.items() if not v]
                if unavailable:
                    log.warning("Skipping unpublished automatic branches: %s", unavailable)
                    cfg = cfg.model_copy(update={k + "_enabled": False for k in unavailable})
                    auxiliary.cfg = cfg
            elif not all(auxiliary.indexes.ids.values()):
                missing = next(k for k, v in auxiliary.indexes.ids.items() if not v)
                raise ValueError(f"No compatible {missing} index. Run hp-rag index {missing}.")

        self.exclusive = cfg.gpu_policy == "exclusive" and cfg.release_models
        if (
            session
            and cfg.persistent_cache
            and cfg.performance_profile != "benchmark"
            and isinstance(llm, Providers)
        ):
            session.disk = Cache(cfg)

        def cached(stage, data, compute):
            return session.cached(stage, data, compute) if session else compute()

        def analysis(s):
            history = recent(task(llm, "analysis"), cfg, s.get("history", []))
            if (
                session
                and session.disk
                and ({cfg.llm_provider} | set(cfg.task_providers.values())) <= LOCAL
            ):
                identities = [
                    llm.for_task(t).identity
                    for t in sorted({"analysis", "answer", *cfg.task_providers})
                ]
                snapshots = auxiliary.indexes.ids if auxiliary else {}
                session.namespace = digest(
                    [
                        "interactive-v1",
                        pipeline_version(),
                        cfg.model_dump(),
                        name,
                        identities,
                        snapshots,
                        s["original_query"],
                        history,
                    ]
                )
            from .query import Analysis

            a = Analysis.model_validate(
                cached(
                    "analysis",
                    [],
                    lambda: analyze(
                        llm,
                        facets.correct(s["original_query"], chapters)
                        if cfg.provider_for("analysis") in LOCAL
                        else s["original_query"],
                        history,
                        chapters,
                    ).model_dump(),
                )
            )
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
            qs = [Query.model_validate(q) for q in s["active"]]
            if use_claims(s) and not s["retry_count"] and len(qs) < 4:
                name = character_name(s["analysis"]["standalone_query"])
                if name and len({q.filters.model_dump_json() for q in qs}) == 1:
                    extra = qs[0].model_copy()
                    extra.query_id = "bio-" + qs[0].query_id
                    extra.query = f"{name} family, friends, personal relationships and role in Harry Potter's life"
                    qs.append(extra)
            return qs

        def search(s):
            qs = queries(s)
            self.charge(len(qs))

            def run_search():
                if (
                    self.exclusive
                    and hasattr(llm, "unload")
                    and (
                        cfg.provider_for("analysis") != cfg.provider_for("answer")
                        or any(
                            (d or cfg.device).startswith("cuda")
                            for d in (cfg.embed_device, cfg.rerank_device)
                        )
                    )
                ):
                    llm.unload()
                try:
                    return retrieve(
                        client,
                        vector_name,
                        qs,
                        model,
                        cfg.concurrency,
                        auxiliary=auxiliary,
                        colbert_pool=cfg.colbert_pool,
                        question=s["analysis"]["standalone_query"],
                    )
                finally:
                    if self.exclusive or pressure(cfg):
                        release(model)

            new, timing = session.retrieve(name, qs, run_search) if session else run_search()
            trace = current.get()
            cached = not any(timing.values())
            if not cached:
                executed = set(stats.get().get("searched", []))
                executed.add("hybrid")
                if auxiliary:
                    for q in qs:
                        executed.update(auxiliary.routes(q, s["analysis"]["standalone_query"]))
                record(searched=sorted(executed))
            if trace:
                if cached:
                    for node in ("encode", *trace.routes):
                        trace.skip(node, "Reused an exact search result")
                else:
                    trace.strategies.update(executed)
                trace.start(
                    "aggregate", previous=len(s["candidates"]), incoming=len(new), cached=cached
                )
            combined = dict(s["candidates"])
            for cid, item in new.items():
                if cid in combined:
                    item["matches"] = {**combined[cid]["matches"], **item["matches"]}
                combined[cid] = item
            if trace:
                trace.passages = len(combined)
                contributions = sum(
                    len(match.get("ranks", {"hybrid": 1}))
                    for item in new.values()
                    for qid, match in item["matches"].items()
                    if qid in timing
                )
                trace.stop(
                    "aggregate",
                    branch_hits=contributions,
                    unique_passages=len(combined),
                    duplicates=len(s["candidates"]) + contributions - len(combined),
                    candidates=passages(combined),
                )
                trace.event(
                    "retrieve", "retrieval_results", "running", dict(passages=len(combined))
                )
            return dict(candidates=combined, hops=s["hops"] + 1, timings={**s["timings"], **timing})

        def use_claims(s):
            return (
                cfg.verify_claims
                and (
                    cfg.provider_for("answer") in LOCAL and claims.suitable(s["analysis"])
                    or cloud_character_parts(s)
                )
            )

        def per_part(s):
            from .providers import Ollama

            return (
                use_claims(s)
                and len(s["analysis"]["retrieval_queries"]) > 1
                and (isinstance(task(llm, "answer"), Ollama) or cloud_character_parts(s))
            )

        def cloud_character_parts(s):
            return (
                cfg.provider_for("answer") in {"groq", "nvidia"}
                and len(s["analysis"]["retrieval_queries"]) > 1
                and bool(character_name(s["analysis"]["standalone_query"]))
            )

        def rank(s):
            self.charge(1)
            qs = queries(s)
            try:
                current = rerank(
                    s["candidates"],
                    qs,
                    session or ranker,
                    cfg=cfg,
                    full=bool(s["retry_count"]) or use_claims(s),
                    diverse=use_claims(s) or cloud_character_parts(s),
                    focus=character_name(s["analysis"]["standalone_query"])
                    if use_claims(s) or cloud_character_parts(s)
                    else "",
                )
            finally:
                if self.exclusive or pressure(cfg):
                    release(ranker)
            for cid, item in s["selected"].items():
                if cid in current:
                    current[cid]["matches"].update(item["matches"])
                else:
                    current[cid] = item
            return dict(selected=current, candidates=s["candidates"])

        def context(s):
            return dict(
                context=cached(
                    "context",
                    list(s["selected"].items()),
                    lambda: optimize(
                        store,
                        s["selected"],
                        s["original_query"],
                        s["history"],
                        llm,
                        cfg,
                        per_part=per_part(s),
                        wide_parts=cloud_character_parts(s),
                        focus=character_name(s["analysis"]["standalone_query"])
                        if use_claims(s) or cloud_character_parts(s)
                        else "",
                    ),
                )
            )

        def evaluate(s):
            covered = {q for r in s["context"] for q in r["matches"]}
            missing = [
                q
                for i, q in enumerate(s["filters"])
                if q not in covered
                and not any(
                    f"retry-{attempt}-{i}" in covered for attempt in range(1, s["retry_count"] + 1)
                )
            ]
            if use_claims(s) and s["context"]:
                # Test sufficiency separately for each facet, including incomplete coverage.
                record(claim_verification=True)
                return dict(next="generate", missing=missing)
            # A small local assessor can veto answerable questions. Let the
            # first draft attempt extraction, then independently verify it.
            from .providers import Ollama

            if (
                s["context"]
                and not missing
                and not s["retry_count"]
                and s["analysis"]["action"] != "decompose"
                and isinstance(task(llm, "answer"), Ollama)
            ):
                return dict(next="generate", missing=[])
            if (
                cfg.performance_profile == "fast"
                and not missing
                and s["context"]
                and not s["retry_count"]
                and len(s["active"]) == 1
                and s["analysis"]["action"] == "direct"
                and stats.get().get("confident", False)
            ):
                add("assess_skipped")
                return dict(next="generate", missing=[])
            from .generation import Verdict

            verdict = Verdict.model_validate(
                cached(
                    "assessment",
                    s["context"],
                    lambda: assess(llm, s["original_query"], s["context"]).model_dump(),
                )
            )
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
            if cloud_character_parts(s):
                # Preserve each part's subject and scope during a retry. A single
                # model-suggested follow-up can otherwise replace every query.
                from .facets import facet

                hints = {
                    "outcome": " death died killed final events",
                    "identity": " identity family relationships godfather",
                }
                return [
                    q["query"] + hints.get(facet(q["query"]), " direct textual evidence")
                    for q in s["analysis"]["retrieval_queries"]
                ]
            name = character_name(s["analysis"]["standalone_query"])
            if name and use_claims(s) and not follow:
                hint = (
                    "family relationships and personal history"
                    if not s["retry_count"]
                    else "what happened, decisions and consequences for Harry Potter"
                )
                return [f"{name} {hint}. {q['query']}" for q in s["analysis"]["retrieval_queries"]]
            return [
                follow or q["query"] + " Find direct textual evidence for the requested fact."
                for q in s["analysis"]["retrieval_queries"]
            ]

        def answer_evidence(s):
            ids = s["revision_ids"]
            return [e for e in s["context"] if e["id"] in ids] if ids else s["context"]

        def answer_key(s):
            if session and session.namespace and not s["revision_ids"]:
                return digest([session.namespace, "verified", answer_evidence(s)])

        def respond(s):
            if per_part(s):
                draft = claims.by_part(llm, cfg, s["analysis"], s["context"])
                return dict(claims=draft, answer=abstain().model_dump())
            if use_claims(s):
                draft = claims.propose(
                    llm, cfg, s["analysis"], s["context"], repair=bool(s["retry_count"])
                )
                return dict(claims=draft, answer=abstain().model_dump())
            if key := answer_key(s):
                if saved := session.disk.read([key]).get(key):
                    if citations(Answer.model_validate(saved), answer_evidence(s)):
                        add("answer_hits")
                        return dict(answer=saved)
            a = generate(
                llm,
                s["analysis"]["standalone_query"]
                if s["analysis"]["action"] == "rewrite"
                else s["original_query"],
                s["history"],
                answer_evidence(s),
                limit=answer_limit(cfg, s["original_query"]),
                revision_window=cfg.context_window if s["revision_ids"] else None,
            )
            return dict(answer=a.model_dump())

        def verify(s):
            if use_claims(s):
                evidence = s["context"]
                kept = []
                a, missing = claims.check(llm, cfg, s["analysis"], evidence, s["claims"], kept=kept)
                if per_part(s) and missing and not s["retry_count"]:
                    wanted = {
                        q["query_id"]
                        for q, t in zip(
                            s["analysis"]["retrieval_queries"], claims.parts(s["analysis"])
                        )
                        if t in missing
                    }
                    reserve = {
                        cid: item
                        for cid, item in s["candidates"].items()
                        if cid not in s["selected"] and wanted.intersection(item["matches"])
                    }
                    extra = optimize(
                        store, reserve, s["original_query"], [], llm, cfg, per_part=True
                    )
                    record(part_retries=len(wanted))
                    try:
                        retry = claims.by_part(llm, cfg, s["analysis"], extra + evidence, missing)
                        expanded = evidence + [
                            r for r in extra if any(c["passage"] == r["id"] for c in retry)
                        ]
                        revised, remaining = claims.check(
                            llm, cfg, s["analysis"], expanded, retry, kept=kept
                        )
                        a, missing, evidence = revised, remaining, expanded
                    except (ConnectionError, QuotaError, ValueError, TimeoutError):
                        # Preserve the independently verified first-pass claims.
                        log.warning("Optional claim retry failed; keeping verified claims")
                refs = citations(a, evidence)
                if refs:
                    return dict(
                        context=evidence,
                        answer=a.model_dump(),
                        references=refs,
                        verified=True,
                        partial=bool(missing),
                        missing=missing,
                        next="finish",
                        claims=[],
                    )
                return dict(
                    next="finish" if per_part(s) else "correct",
                    verified=False,
                    claims=[],
                    missing=["No verified statements"],
                    follow_up="",
                    references=[],
                    answer=abstain().model_dump(),
                )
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
            key = answer_key(s)
            reused = key and session.disk.read([key]).get(key) == s["answer"]
            if refs and (reused or verify_answer(llm, s["analysis"]["standalone_query"], cited, a)):
                if key and not reused:
                    session.disk.write({key: s["answer"]})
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
        finalize = None
        if cfg.pipeline_mode == "optimized":
            from .optimized import build_nodes

            nodes, fixed, finalize = build_nodes(
                cfg, chapters, name, client, store, model, llm, ranker, auxiliary, self
            )
        graph.add_edge(START, "analyze")
        for key, fn in nodes.items():
            graph.add_node(key, wrap(key, fn))
            graph.add_conditional_edges(
                key, lambda s, k=key: "finish" if s.get("failure") else fixed.get(k, s.get("next"))
            )
        def finish_optimized(s):
            updates = finalize(s) if finalize else None
            if updates:
                s = dict(s, **updates)
            return dict(finish(s), **(updates or {}))

        graph.add_node("finish", finish_optimized if finalize else finish)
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
                    claims=[],
                    partial=False,
                    failure="",
                    failure_stage="",
                    next="",
                    follow_up="",
                ),
                config,
            )
        finally:
            self.llm.guard = None
