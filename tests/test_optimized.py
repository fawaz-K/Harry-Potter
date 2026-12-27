from types import SimpleNamespace

import pytest
from test_workflow import Mock, create

from hp_rag.generation import Answer
from hp_rag.optimized import Bundle, Part, Plan, Search, Statement, Support, Verdicts, plan
from hp_rag.routing import Auxiliary


class Planner(Mock):
    def __init__(self, multipart=False, reject=False, bad_id=False):
        self.multipart = multipart
        self.reject = reject
        self.bad_id = bad_id
        self.requests = []

    def ask(self, instruction, data, schema, **kwargs):
        self.requests.append((schema, data))
        if schema is Plan:
            q = data["question"]
            parts = ["Who carried the key?", "Where was the key?"] if self.multipart else [q]
            return Plan(
                domain="in_domain",
                complexity="complex" if self.multipart else "simple",
                corrected_query=q,
                clarification=None,
                parts=[
                    Part(question=p, intent="fact", book_ids=[], chapter_numbers=[]) for p in parts
                ],
            )
        if schema is Answer:
            return Answer(
                answer="Mira carried it.",
                insufficient_evidence=False,
                citations=["invented" if self.bad_id else data["evidence"][0]["id"]],
            )
        if schema is Support:
            unsupported = self.reject and data["question"] in (
                "Where was the key?",
                "Locate the key",
            )
            return Support(
                supported=not unsupported,
                reason="test",
                follow_up="Locate the key" if unsupported else None,
            )
        if schema is Search:
            return Search(query="Mira lifted the key")
        if schema is Bundle:
            cid = data["evidence"][0]["id"]
            return Bundle(
                statements=[
                    Statement(part=int(p["query_id"]), text="Mira carried it.", citations=[cid])
                    for p in data["parts"]
                ]
            )
        if schema is Verdicts:
            n = len(data["statements"])
            rows = {r["id"]: r["text"] for r in data["evidence"]}
            return Verdicts(
                supported=[True] * n,
                reasons=["joint support"] * n,
                quotes=[
                    [" ".join(rows[cid].split()[:8]) for cid in c["citations"]]
                    for c in data["statements"]
                ],
            )
        return super().ask(instruction, data, schema, **kwargs)


def test_simple_path_checks_the_answer(tmp_path):
    llm = Planner()
    state = create(tmp_path, llm=llm).run("Who carried the key?", "a")
    assert state["verified"]
    assert [schema for schema, _ in llm.requests] == [Plan, Answer, Verdicts]


def test_complex_partial_and_one_retry(tmp_path):
    llm = Planner(multipart=True, reject=True)
    state = create(tmp_path, llm=llm).run("Who and where?", "a")
    assert state["verified"] and state["partial"]
    assert state["missing"] == ["2"] and state["retry_count"] == 1
    assert state["active"][0]["query_id"] == "retry-2"
    assert "couldn’t verify" in state["answer"]["answer"]
    assert sum(schema is Plan for schema, _ in llm.requests) == 1


def test_invalid_citations_never_returned(tmp_path):
    state = create(tmp_path, llm=Planner(bad_id=True)).run("Who?", "a")
    assert not state["verified"] and not state["references"]
    assert state["retry_count"] == 1


def test_scope_only_from_user_and_parts_can_search_globally(tmp_path):
    class ScopePlanner(Planner):
        def ask(self, instruction, data, schema, **kwargs):
            return Plan(
                domain="in_domain",
                complexity="complex",
                corrected_query=data["question"],
                clarification=None,
                parts=[
                    Part(
                        question="Who spoke in book 2 chapter 1?",
                        intent="fact",
                        book_ids=[2, 7],
                        chapter_numbers=[1, 99],
                    ),
                    Part(
                        question="Where did they go?",
                        intent="fact",
                        book_ids=[2],
                        chapter_numbers=[1],
                    ),
                ],
            )

    a, _, _ = plan(
        ScopePlanner(),
        "Who spoke in book 2 chapter 1 and where did they go?",
        [],
        app_chapters(tmp_path),
    )
    assert a.retrieval_queries[0].filters.book_ids == [2]
    assert a.retrieval_queries[0].filters.chapter_numbers == [1]
    assert not a.retrieval_queries[1].filters.book_ids
    assert not a.retrieval_queries[1].filters.chapter_numbers


def app_chapters(tmp_path):
    from sample_books import fixture

    from hp_rag.ingest import load

    return load(fixture(tmp_path))[1]


def test_shared_explicit_scope_applies_to_all_parts(tmp_path):
    a, _, _ = plan(
        Planner(multipart=True),
        "In book 2 chapter 1, who carried the key and where was it?",
        [],
        app_chapters(tmp_path),
    )
    assert all(q.filters.book_ids == [2] for q in a.retrieval_queries)
    assert all(q.filters.chapter_numbers == [1] for q in a.retrieval_queries)


def test_planned_auxiliary_routes_are_narrow():
    aux = object.__new__(Auxiliary)
    aux.cfg = SimpleNamespace(raptor_enabled=True, graph_enabled=True)
    aux.planned = {"1": "raptor", "2": "graph", "3": None}
    assert aux.routes(SimpleNamespace(query_id="1"), "anything") == ["hybrid", "raptor"]
    assert aux.routes(SimpleNamespace(query_id="2"), "anything") == ["hybrid", "graph"]
    assert aux.routes(SimpleNamespace(query_id="3"), "theme and family") == ["hybrid"]


def test_manual_retrieval_modes_override_intent():
    from hp_rag.config import Settings
    from hp_rag.routing import planned_routes

    cfg = Settings(_env_file=None, strategy="enabled", raptor_enabled=True, graph_enabled=True)
    aux = object.__new__(Auxiliary)
    aux.cfg = cfg
    aux.planned = {"1": planned_routes(cfg, "fact")}
    assert aux.routes(SimpleNamespace(query_id="1"), "Who is Harry?") == [
        "hybrid",
        "raptor",
        "graph",
    ]
    cfg.graph_enabled = False
    assert planned_routes(cfg, "fact") == ["hybrid", "raptor"]
    cfg.strategy = "auto"
    assert planned_routes(cfg, "fact") == ["hybrid"]
    assert planned_routes(cfg, "theme") == ["hybrid", "raptor"]
    assert planned_routes(cfg, "multihop") == ["hybrid"]


@pytest.mark.parametrize(
    ("quote", "accepted"),
    [("the hottest day was ending.", 1), ("The coldest day was ending.", 0)],
)
def test_quote_match_ignores_case_only(quote, accepted):
    from hp_rag.optimized import build_nodes

    class Judge:
        def ask(self, instruction, data, schema, **kwargs):
            return Verdicts(supported=[True], reasons=["ok"], quotes=[[quote]])

    nodes, _, _ = build_nodes(
        SimpleNamespace(output_tokens=1024),
        [],
        "test",
        None,
        None,
        None,
        Judge(),
        None,
        None,
        SimpleNamespace(vector_name="test"),
    )
    state = dict(
        complex_path=True,
        context=[dict(id="E1", text="The hottest day was ending.")],
        part_context={"1": [{"id": "E1"}]},
        analysis=dict(retrieval_queries=[dict(query_id="1", query="When?")]),
        claims=[dict(part=1, text="A hot day ended.", citations=["E1"])],
        accepted=[],
        assessments={},
    )
    assert len(nodes["verify"](state)["accepted"]) == accepted


def test_joint_passage_claim_verification():
    from hp_rag.optimized import build_nodes

    class JointJudge:
        def ask(self, instruction, data, schema, **kwargs):
            assert schema is Verdicts
            assert {r["id"] for r in data["evidence"]} == {"E1", "E2"}
            assert data["statements"][0]["citations"] == ["E1", "E2"]
            return Verdicts(
                supported=[True],
                reasons=["Both scenes establish the event"],
                quotes=[["Mira dropped the key.", "She could not open the door."]],
            )

    nodes, _, _ = build_nodes(
        SimpleNamespace(output_tokens=1024),
        [],
        "test",
        None,
        None,
        None,
        JointJudge(),
        None,
        None,
        SimpleNamespace(vector_name="test"),
    )
    state = dict(
        complex_path=True,
        context=[
            dict(id="E1", text="Mira dropped the key."),
            dict(id="E2", text="She could not open the door."),
        ],
        part_context={"1": [{"id": "E1"}, {"id": "E2"}]},
        analysis=dict(retrieval_queries=[dict(query_id="1", query="Why was she locked out?")]),
        claims=[
            dict(
                part=1,
                text="Mira could not open the door after dropping the key.",
                citations=["E1", "E2"],
            )
        ],
        accepted=[],
    )
    result = nodes["verify"](state)
    assert result["next"] == "finish" and len(result["accepted"]) == 1


def test_rejected_simple_answer_is_searched_in_new_words(tmp_path):
    llm = Planner(bad_id=True)
    state = create(tmp_path, llm=llm).run("Who carried the key?", "a")
    assert not state["verified"] and state["retry_count"] == 1
    assert state["active"][0]["query"] == "Mira lifted the key"
    assert [schema for schema, _ in llm.requests] == [Plan, Answer, Search, Answer]


def test_simple_answer_its_passage_does_not_support_is_withheld(tmp_path):
    class Doubting(Planner):
        def ask(self, instruction, data, schema, **kwargs):
            value = super().ask(instruction, data, schema, **kwargs)
            if schema is Verdicts:
                value.supported = [False] * len(value.supported)
            return value

    llm = Doubting()
    state = create(tmp_path, llm=llm).run("Who carried the key?", "a")
    assert not state["verified"] and not state["references"] and state["retry_count"] == 1
    assert state["answer"]["insufficient_evidence"]


def test_fallback_only_after_provider_failure(tmp_path, monkeypatch):
    from hp_rag.config import Settings
    from hp_rag.providers import Providers

    providers = Providers(
        Settings(_env_file=None, root=tmp_path, llm_provider="qwen", llm_fallbacks=["ollama"])
    )
    calls = []

    class Model:
        def __init__(self, provider):
            self.provider = provider

        def ask(self, *args, **kwargs):
            calls.append(self.provider)
            if self.provider == "qwen":
                raise TimeoutError()
            return Answer(answer="Mira.", citations=["E1"], insufficient_evidence=False)

    monkeypatch.setattr(providers, "for_provider", lambda p: Model(p))
    assert providers.primary_ask("answer", {}, Answer).answer == "Mira."
    assert calls == ["qwen", "ollama"]
    assert providers.last_provider == "ollama"


def test_cloud_fallback_order_preserves_request(tmp_path, monkeypatch):
    from hp_rag.config import Settings
    from hp_rag.gemini import ProviderConfigurationError, QuotaError
    from hp_rag.providers import Providers

    providers = Providers(
        Settings(
            _env_file=None,
            root=tmp_path,
            llm_provider="groq",
            llm_fallbacks=["nvidia", "gemini", "ollama"],
            offline=False,
        )
    )
    calls = []
    payload = {"question": "Who carried the key?"}

    class Model:
        def __init__(self, provider):
            self.provider = provider

        def ask(self, instruction, data, schema, **kwargs):
            calls.append(self.provider)
            assert data == payload
            if self.provider == "groq":
                raise QuotaError()
            if self.provider == "nvidia":
                raise ProviderConfigurationError()
            return Answer(answer="Mira.", citations=["E1"], insufficient_evidence=False)

    monkeypatch.setattr(providers, "for_provider", lambda p: Model(p))
    assert providers.primary_ask("answer", payload, Answer).answer == "Mira."
    assert calls == ["groq", "nvidia", "gemini"]


def test_trace_accepts_complex_verification_result():
    from hp_rag.tracing import Trace

    events = []
    trace = Trace("request", "conversation", events.append, "groq", "test")
    trace.start("verify")
    trace.end_stage(
        "verify",
        dict(accepted=[dict(part=1)], missing=["2"], next="correct"),
        {},
        None,
        None,
    )
    assert events[-1]["metadata"]["verified"] is True
    assert events[-1]["metadata"]["partial"] is True


def test_cut_off_local_reply_retries_with_full_budget(tmp_path):
    from hp_rag.config import Settings
    from hp_rag.providers import Ollama

    llm = object.__new__(Ollama)
    llm.cfg = Settings(_env_file=None, root=tmp_path, output_tokens=1024)
    llm.stream_callback, llm.valid, llm.invalid = None, 0, 0
    limits = []

    def stream(messages, *, limit, **kwargs):
        limits.append(limit)
        if limit < 1024:
            raise ValueError("Ollama did not complete within the output budget")
        yield '{"supported": true, "reason": "ok", "follow_up": null}'

    llm.stream = stream
    assert llm.ask("Judge.", {}, Support, limit=512).supported
    assert limits == [512, 1024]


def test_drafting_model_sees_no_offsets_to_splice_into_ids():
    from hp_rag.optimized import labeled

    row = dict(id="abc", source_id="b1:c1", start=0, end=9, book_id=1, text="Mira ran.")
    evidence, labels = labeled([row])
    assert evidence == [dict(id="E1", book_id=1, text="Mira ran.")]
    assert labels == {"E1": "abc"}


@pytest.mark.parametrize(("before", "retry", "calls"), [(True, 1, 0), (False, 1, 1), (True, 0, 1)])
def test_retry_keeps_earlier_support(before, retry, calls):
    from hp_rag.optimized import build_nodes

    asked = []

    class Judge:
        def ask(self, instruction, data, schema, **kwargs):
            asked.append(data)
            return Support(supported=False, follow_up=None, reason="changed its mind")

    nodes, _, _ = build_nodes(
        SimpleNamespace(output_tokens=1024),
        [],
        "test",
        None,
        None,
        None,
        Judge(),
        None,
        None,
        SimpleNamespace(vector_name="test"),
    )
    result = nodes["assess"](
        dict(
            complex_path=True,
            retry_count=retry,
            active=[dict(query_id="retry-1" if retry else "1")],
            part_context={"1": [dict(id="E1", text="Mira ran.")]},
            analysis=dict(retrieval_queries=[dict(query_id="1", query="Who ran?")]),
            assessments={"1": dict(supported=before, follow_up=None, reason="first")},
            intents={"1": "fact"},
        )
    )
    assert len(asked) == calls
    assert result["missing"] == ([] if before and retry else ["1"])
