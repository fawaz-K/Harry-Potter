import json
from types import SimpleNamespace

from sample_books import fixture
from test_storage import Encoder

from hp_rag.chunking import hierarchy
from hp_rag.config import Settings
from hp_rag.conversation import recent, reset, saver
from hp_rag.gemini import Gemini
from hp_rag.generation import Answer, Verdict, Verification
from hp_rag.ingest import load
from hp_rag.orchestration import Assistant
from hp_rag.query import Analysis, Query
from hp_rag.storage import Store


class Mock:
    supported = True

    def ask(self, instruction, data, schema, **kwargs):
        if schema == Analysis:
            q = data["question"]
            chat = q == "Hello"
            return Analysis(
                original_query=q,
                standalone_query=q,
                action="direct",
                domain="conversational" if chat else "in_domain",
                retrieval_queries=[] if chat else [Query(query_id="one", query=q, route="global")],
            )
        if schema == Verification:
            return Verification(supported=self.supported)
        if schema == Verdict:
            return Verdict(
                supported=self.supported,
                missing=[] if self.supported else ["key"],
                follow_up="Which key?",
            )
        if schema == Answer:
            return Answer(
                answer="Mira.", citations=[data["evidence"][0]["id"]], insufficient_evidence=False
            )
        raise AssertionError(schema)

    def count(self, text, *args):
        return len(text) // 4

    def scores(self, pairs):
        return [0.9] * len(pairs)


class Client:
    def __init__(self, child):
        self.child = child

    def query_points(self, **kwargs):
        return SimpleNamespace(points=[SimpleNamespace(payload=self.child, score=0.04)])


def create(tmp_path, checkpoint=None, llm=None, interactive=False, **kw):
    # Existing workflow tests exercise the preserved legacy graph.
    kw.setdefault("pipeline_mode", "legacy")
    cfg = Settings(root=tmp_path, **kw)
    v, ch = load(fixture(tmp_path))
    store = Store(tmp_path)
    p, cc = next(hierarchy(ch[0], v, Encoder(), cfg))
    with store.db:
        store.db.execute(
            "INSERT OR REPLACE INTO parents VALUES(?,?)", (p["parent_id"], json.dumps(p))
        )
    llm = llm or Mock()
    from hp_rag.chat import ChatSession

    encoder = Encoder()
    session = ChatSession(encoder, llm) if interactive else None
    return Assistant(
        cfg, ch, "test", Client(cc[0]), store, encoder, llm, llm, checkpoint, session=session
    )


def test_flow(tmp_path):
    app = create(tmp_path)
    s = app.run("Who carried the key?", "a")
    assert s["verified"] and len(s["references"]) == 1
    assert s["trace"] == [
        "analyze",
        "route",
        "retrieve",
        "rerank",
        "optimize",
        "assess",
        "generate",
        "verify",
        "finish",
    ]
    assert app.run("Hello", "b")["trace"] == ["analyze", "route", "finish"]
    assert len(app.run("Hello", "a")["history"]) == 2
    app.llm.supported = False
    result = app.run("Which key?", "a")
    assert (
        result["retry_count"] == 2
        and result["hops"] == 2
        and result["answer"]["insufficient_evidence"]
    )
    assert len(result["candidates"][next(iter(result["candidates"]))]["matches"]) == 2


def test_limits(tmp_path):
    result = create(tmp_path, tool_calls=1).run("Who?", "a")
    assert result["failure"] == "Limit" and not result["verified"]


def test_disabled_gemini_follow_up_preserves_the_thread(tmp_path):
    gemini = Gemini(Settings(root=tmp_path, gemini_enabled=False))

    class CachedFirstTurn(Mock):
        def ask(self, instruction, data, schema, **kwargs):
            if schema == Analysis and data["question"] == "Why did she carry it?":
                return gemini.ask(instruction, data, schema, **kwargs)
            return super().ask(instruction, data, schema, **kwargs)

    try:
        app = create(tmp_path, llm=CachedFirstTurn(), interactive=True)
        first = app.run("Who carried the key?", "same-thread")
        failed = app.run("Why did she carry it?", "same-thread")
        assert first["verified"]
        assert failed["failure"] == "GeminiDisabledError"
        assert failed["failure_stage"] == "analyze"
        assert "GEMINI_ENABLED=true" in failed["answer"]["answer"]
        assert failed["history"] == first["history"]
        assert failed["references"] == [] and gemini.calls == 0
        resumed = app.run("Who carried the key?", "same-thread")
        assert resumed["verified"] and len(resumed["history"]) == 2
    finally:
        gemini.db.close()


def test_long_history_keeps_recent_turns_and_condenses_only_older_ones(tmp_path):
    cfg = Settings(root=tmp_path, recent_turns=2, history_limit=10)
    turns = [dict(user=f"Question {i}", assistant=f"Answer {i}") for i in range(4)]

    class Historian(Mock):
        def ask(self, instruction, data, schema, **kwargs):
            assert data == turns[:2]
            return schema(summary="Earlier conversation")

    assert recent(Historian(), cfg, turns) == [dict(summary="Earlier conversation"), *turns[2:]]
    assert recent(Mock(), cfg, turns[-2:]) == turns[-2:]


def test_restart(tmp_path):
    cfg = Settings(root=tmp_path)
    db = saver(cfg)
    create(tmp_path, db).run("Hello", "persistent")
    db.conn.close()
    db = saver(cfg)
    assert len(create(tmp_path, db).run("Hello", "persistent")["history"]) == 2
    db.conn.close()
    reset(cfg, "persistent")
    db = saver(cfg)
    assert len(create(tmp_path, db).run("Hello", "persistent")["history"]) == 1
    db.conn.close()
