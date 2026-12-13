from threading import Event
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from test_workflow import Mock, create

from hp_rag.chat import ChatSession
from hp_rag.config import Settings
from hp_rag.gemini import MODEL_CHECK_SECONDS, Gemini
from hp_rag.generation import Verdict
from hp_rag.query import Query, Scope


def test_exact_retry_rebinds_ids_and_isolates_mutations():
    session = ChatSession(None, None)
    q = Query(query="Who visited?", query_id="first", route="global")
    calls = []

    def search():
        calls.append(1)
        return {"a": {"matches": {q.query_id: {"rank": 1}}}}, {q.query_id: 3.0}

    def run(name="published"):
        return session.retrieve(name, [q], search)

    session.begin()
    hits, _ = run()
    hits["a"]["matches"]["first"]["score"] = 0.3
    hits["extra"] = {}
    q.query_id = "second"
    assert run() == ({"a": {"matches": {"second": {"rank": 1}}}}, {"second": 0.0})
    assert len(calls) == 1
    run("new-build")
    q.filters = Scope(book_ids=[1])
    q.route = "filtered"
    run()
    q.query = "Who returned?"
    run()
    session.begin()
    run()
    assert len(calls) == 5


def test_preload_overlaps_analysis_and_runs_once():
    started, release = Event(), Event()
    loads = []

    class Encoder:
        tokenizer = object()

        @property
        def model(self):
            loads.append("load")
            started.set()
            assert release.wait(5)
            return object()

    session = ChatSession(Encoder(), SimpleNamespace(model=object()), preload=True)
    session.begin()
    assert started.wait(5)
    session.wait("analyze")
    release.set()
    session.wait("retrieve")
    session.wait("rerank")
    session.begin()
    assert loads == ["load"]


def test_retry_equivalence_and_fresh_turn(tmp_path):
    class Counting(Mock):
        supported = False
        batches = 0

        def scores(self, pairs):
            self.batches += 1
            return super().scores(pairs)

    llm = Counting()
    app = create(tmp_path, llm=llm, interactive=True)
    one = app.run("Who carried the key?", "one")
    assert one["hops"] == 2 and one["retry_count"] == 2 and llm.batches == 2
    assert set(next(iter(one["selected"].values()))["matches"]) == {"one", "retry-1-0"}
    reference = create(tmp_path, llm=Counting()).run("Who carried the key?", "reference")
    for k in ("answer", "trace", "candidates", "selected", "context", "references", "verified"):
        assert one[k] == reference[k]
    app.run("Who carried the key?", "one")
    assert llm.batches == 4


def test_model_check_cache_expiry_and_key_isolation(tmp_path, monkeypatch):
    from google import genai

    checks = []
    clock = [10000.0]

    def get(model):
        checks.append(model)
        return SimpleNamespace(name="models/" + model, supported_actions=["generateContent"])

    monkeypatch.setattr("hp_rag.gemini.time", SimpleNamespace(time=lambda: clock[0]))
    monkeypatch.setattr(
        genai, "Client", lambda **kw: SimpleNamespace(models=SimpleNamespace(get=get))
    )
    cfg = Settings(root=tmp_path, gemini_enabled=True, gemini_api_key="private-test", rpm=30)
    Gemini(cfg).connect()
    Gemini(cfg).connect()
    assert len(checks) == 2
    clock[0] += MODEL_CHECK_SECONDS
    Gemini(cfg).connect()
    assert len(checks) == 4
    other = Settings(root=tmp_path, gemini_enabled=True, gemini_api_key="private-other", rpm=30)
    g = Gemini(other)
    g.connect()
    assert len(checks) == 6 and "private-" not in str(
        g.db.execute("SELECT * FROM cache").fetchall()
    )
    with pytest.raises(RuntimeError, match="disabled"):
        Gemini(cfg.model_copy(update={"gemini_enabled": False})).connect()


def test_wait_measurement_and_redaction(tmp_path, monkeypatch, caplog):
    clock = [10000.0]
    monkeypatch.setattr(
        "hp_rag.gemini.time",
        SimpleNamespace(
            time=lambda: clock[0], sleep=lambda delay: clock.__setitem__(0, clock[0] + delay)
        ),
    )
    g = Gemini(Settings(root=tmp_path, rpm=1, gemini_enabled=False))
    g.reserve()
    clock[0] += 15
    response = SimpleNamespace(
        text="private-output",
        usage_metadata=SimpleNamespace(total_token_count=1),
        candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")],
    )
    g.client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kw: response))
    with pytest.raises(ValidationError):
        g.ask("private-input", {}, Verdict)
    assert g.wait_seconds == 45
    assert "MAX_TOKENS" in caplog.text and "private" not in caplog.text
    assert not g.db.execute("SELECT * FROM cache").fetchall()
