"""Regressions for the repository audit."""

import re
import sqlite3
from contextlib import closing
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from test_optimized import Planner
from test_workflow import create

from hp_rag import colab, gemini, indexes, optimized, web
from hp_rag.config import Settings
from hp_rag.generation import Answer
from hp_rag.graph import RELATION_CUES
from hp_rag.groq_provider import GroqModel
from hp_rag.optimized import Bundle, Support, Verdicts
from hp_rag.performance import stage_name, stats
from hp_rag.providers import LocalError, Ollama, Providers
from hp_rag.query import Query, Scope
from hp_rag.retrieval import lexical_ids
from hp_rag.tracing import Trace


def test_local_choice_never_falls_back_to_cloud(tmp_path):
    cfg = Settings(_env_file=None, root=tmp_path, llm_provider="qwen")
    assert cfg.llm_fallbacks == ["ollama"]


def test_late_failure_keeps_verified_statements(tmp_path):
    class Fails(Planner):
        def ask(self, instruction, data, schema, **kwargs):
            retried = sum(s is Support for s, _ in self.requests) > 1
            if schema is Support and data["question"] == "Where was the key?" and retried:
                raise ValueError("boom")
            return super().ask(instruction, data, schema, **kwargs)

    llm = Fails(multipart=True, reject=True)
    state = create(tmp_path, llm=llm).run("Who and where?", "a")
    assert state["verified"] and state["partial"] and not state["failure"]
    assert state["answer"]["answer"].startswith("Mira carried it.")


def test_outcome_search_skips_question_words():
    seen = []

    class DB:
        def execute(self, sql, params):
            seen.append(params[0])
            return []

    scope = Scope(book_ids=[], chapter_numbers=[])
    lexical_ids(DB(), Query(query_id="1", query="Did Mira die?", route="global", filters=scope))
    assert any(m.startswith('"Mira" AND') for m in seen)


def test_hung_provider_is_not_retried_when_fallback_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(gemini.time, "sleep", lambda _: None)
    model = GroqModel(Settings(_env_file=None, root=tmp_path))
    model.fail_fast = True
    calls = []

    def hang():
        calls.append(1)
        raise httpx.ReadTimeout("x")

    with pytest.raises(ConnectionError):
        model.request(hang)
    model.db.close()
    assert len(calls) == 1


def test_local_fallback_trims_cloud_sized_evidence(tmp_path):
    cfg = Settings(_env_file=None, root=tmp_path, llm_provider="groq", llm_fallbacks=["ollama"])
    llm = Providers(cfg)
    sent = []

    class Down:
        def ask(self, *args, **kwargs):
            raise ConnectionError("down")

    class Local:
        def count(self, text):
            return len(text)

        def ask(self, instruction, data, schema, **kwargs):
            sent.extend(data["evidence"])
            return "ok"

    llm.pool.update(groq=Down(), ollama=Local())
    rows = [dict(id=f"E{i}", text="x" * 1000) for i in range(8)]
    assert llm.primary_ask("Answer.", dict(evidence=rows), Answer) == "ok"
    assert 0 < len(sent) < len(rows) and sent == rows[: len(sent)]


def test_late_failure_after_passing_assessment_still_reports_missing_part(tmp_path):
    class Fails(Planner):
        def ask(self, instruction, data, schema, **kwargs):
            if schema is Bundle and any(s is Bundle for s, _ in self.requests):
                raise ValueError("boom")
            value = super().ask(instruction, data, schema, **kwargs)
            if schema is Support and sum(s is Support for s, _ in self.requests) > 2:
                return Support(supported=True, reason="found", follow_up=None)
            if schema is Bundle:
                return Bundle(statements=[s for s in value.statements if s.part == 1])
            return value

    llm = Fails(multipart=True, reject=True)
    state = create(tmp_path, llm=llm).run("Who and where?", "a")
    assert state["partial"] and state["missing"] == ["2"] and not state["failure"]
    assert "Where was the key?" in state["answer"]["answer"]


def test_retry_trim_keeps_the_new_passage(tmp_path, monkeypatch):
    def record(cid, query_id):
        anchor = {cid: dict(matches={query_id: dict(rerank=1)})}
        return dict(id=cid, text=cid, anchors=anchor, matches={query_id: True})

    monkeypatch.setattr(
        optimized, "optimize", lambda store, rows, *a: [record(c, "retry-1") for c in rows]
    )
    cfg = Settings(_env_file=None, root=tmp_path, llm_provider="qwen")

    class LLM:
        last_provider = "qwen"

        def count(self, text):
            return cfg.context_window if '"old"' in text and '"new"' in text else 0

    owner = SimpleNamespace(vector_name="", session=None)
    nodes, _, _ = optimized.build_nodes(cfg, [], "", None, None, None, LLM(), None, None, owner)
    query = Query(query_id="retry-1", query="Where?", route="global").model_dump()
    out = nodes["optimize"](
        dict(
            active=[query],
            selected={"new": dict(matches={"retry-1": dict(rerank=1)})},
            part_context={"1": [record("old", "1")]},
            analysis=dict(retrieval_queries=[query]),
            complex_path=False,
            retry_count=1,
            accepted=[],
        )
    )
    assert [r["id"] for r in out["context"]] == ["new"]


def test_cloud_prompt_puts_best_passage_first(tmp_path, monkeypatch):
    def record(cid, rank):
        anchor = {cid: dict(matches={"1": dict(rerank=rank)})}
        return dict(id=cid, text=cid, anchors=anchor, matches={"1": True})

    monkeypatch.setattr(
        optimized, "optimize", lambda *a: [record("early", 2), record("best", 1)]
    )
    cfg = Settings(_env_file=None, root=tmp_path, llm_provider="groq", llm_fallbacks=["ollama"])
    llm = SimpleNamespace(last_provider="groq", count=lambda text: 0)
    owner = SimpleNamespace(vector_name="", session=None)
    nodes, _, _ = optimized.build_nodes(cfg, [], "", None, None, None, llm, None, None, owner)
    query = Query(query_id="1", query="Where?", route="global").model_dump()
    state = dict(active=[query], selected={}, part_context={}, complex_path=False, retry_count=0)
    assert [r["id"] for r in nodes["optimize"](state)["context"]] == ["best", "early"]


def test_web_choice_is_honored_despite_answer_task_override(tmp_path, monkeypatch):
    class Isolated(Settings):
        model_config = {**Settings.model_config, "env_file": None}

        def __init__(self, **kwargs):
            base = dict(root=tmp_path, llm_provider="groq", task_providers={"answer": "qwen"})
            super().__init__(**(base | kwargs))

    monkeypatch.setattr(web, "Settings", Isolated)
    turn = web.Turn(conversation_id=uuid4(), question="Who?", provider="qwen")
    assert web.settings(turn).llm_provider == "qwen"


@pytest.mark.parametrize(
    "kind,runtime,readable",
    [
        ("graph", "0.40.26", ["0.40.26", "0.40.25"]),
        ("raptor", "0.40.26", ["0.40.26", "0.40.25", "0.40.22"]),
        ("graph", "0.40.27", ["0.40.27"]),
    ],
)
def test_published_snapshots_stay_readable_after_ollama_patch(
    tmp_path, monkeypatch, kind, runtime, readable
):
    def meta(version, digest="abc"):
        identity = ("qwen3.5:4b-q4_K_M", digest, version)
        return dict(kind=kind, models=dict(extraction=identity))

    monkeypatch.setattr(indexes, "signature", lambda *a: meta(runtime))
    cfg = Settings(_env_file=None, root=tmp_path)
    keys = list(indexes.read_keys(cfg, None, kind, "build"))
    assert keys == [
        indexes.publication_key("build", meta(v), 0, layout)
        for layout in indexes.LAYOUTS[kind]
        for v in readable
    ]
    assert indexes.publication_key("build", meta("0.40.25", "other"), 0) not in keys


def test_colab_search_reranks_with_the_current_signature(tmp_path, monkeypatch):
    child = dict(book_id=1, chapter_number=1, source_id="b1:c1", start=0, end=3, original_text="key")
    found = {"c": dict(child=child, matches={"0": dict(rank=1, score=1.0)})}

    class Encoder:
        def __init__(self, cfg):
            pass

        def scores(self, pairs):
            return [1.0] * len(pairs)

    cfg = Settings(_env_file=None, root=tmp_path, offline=True, llm_provider="qwen")
    monkeypatch.setattr(colab, "QdrantClient", lambda **kw: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(colab, "search_collection", lambda *a: "name")
    monkeypatch.setattr(colab, "retrieve", lambda *a, **kw: (found, None))
    monkeypatch.setattr(colab, "BGE", lambda cfg: None)
    monkeypatch.setattr(colab, "CrossEncoder", Encoder)
    query = Query(query_id="0", query="Where?", route="global")
    assert [r["text"] for r in colab._search(cfg, "name", [query], "Where?")] == ["key"]


def test_failed_turn_does_not_reuse_the_previous_turn(tmp_path):
    class Breaks(Planner):
        broken = False

        def ask(self, instruction, data, schema, **kwargs):
            if self.broken:
                raise ValueError("boom")
            return super().ask(instruction, data, schema, **kwargs)

    llm = Breaks(multipart=True)
    app = create(tmp_path, llm=llm)
    assert app.run("Who and where?", "a")["verified"]
    llm.broken = True
    state = app.run("Who and where?", "a")
    assert state["failure"] == "ValueError" and not state["verified"]
    assert "Could not complete" in state["answer"]["answer"]


@pytest.mark.parametrize("bad_replies,verified", [(1, True), (99, False)])
def test_wrong_verdict_count_retries_then_rejects(tmp_path, bad_replies, verified):
    class Miscounts(Planner):
        asked = []

        def ask(self, instruction, data, schema, **kwargs):
            value = super().ask(instruction, data, schema, **kwargs)
            if schema is Verdicts:
                self.asked.append(instruction)
                if len(self.asked) <= bad_replies:
                    return Verdicts(supported=[True], reasons=["ok"], quotes=value.quotes[:1])
            return value

    llm = Miscounts(multipart=True)
    llm.asked = []
    state = create(tmp_path, llm=llm).run("Who and where?", "a")
    assert not state["failure"] and state["verified"] is verified
    assert "exactly 2" in llm.asked[1] and llm.asked[0] != llm.asked[1]


def test_multi_statement_reply_shows_a_live_draft():
    events = []
    trace = Trace("r", "c", events.append, "qwen", "m")
    trace.start("generate")
    trace.token('{"statements":[{"part":1,"text":"Mira carried it.","citations":["E1"]},')
    trace.token('{"part":2,"text":"It was at the')
    assert events[-1]["metadata"]["draft"] == "Mira carried it. It was at the"


def test_answering_provider_is_recorded(tmp_path, monkeypatch):
    cfg = Settings(_env_file=None, root=tmp_path, llm_provider="groq", llm_fallbacks=["nvidia"])
    llm = Providers(cfg)

    class Model:
        def __init__(self, fails):
            self.fails = fails

        def ask(self, *args, **kwargs):
            if self.fails:
                raise ConnectionError
            return 1

    models = dict(groq=Model(True), nvidia=Model(False))
    monkeypatch.setattr(llm, "for_provider", lambda name: models[name])
    data = {}
    token = stats.set(data)
    stage = stage_name.set("generate")
    try:
        assert llm.primary_ask("x", {}, None) == 1
    finally:
        stage_name.reset(stage)
        stats.reset(token)
    assert data["answered_by"] == "nvidia"


def test_index_stays_readable_while_ollama_is_stopped(tmp_path, monkeypatch):
    cfg = Settings(_env_file=None, root=tmp_path, llm_provider="qwen")
    llm = Providers(cfg)
    up = True

    def identity(self):
        if not up:
            raise LocalError("Ollama tags failed")
        return ("qwen3.5:4b-q4_K_M", "abc", "0.40.26")

    monkeypatch.setattr(Ollama, "identity", property(identity))
    with pytest.raises(LocalError):
        up = False
        list(indexes.read_keys(cfg, llm, "raptor", "build"))
    up = True
    keys = list(indexes.read_keys(cfg, llm, "raptor", "build"))
    up = False
    assert list(indexes.read_keys(cfg, llm, "raptor", "build")) == keys
    cfg.qwen_model = cfg.ollama_model = "qwen3.5:9b-q4_K_M"
    with pytest.raises(LocalError):
        list(indexes.read_keys(cfg, Providers(cfg), "raptor", "build"))


def test_builder_reuses_checkpoints_from_earlier_patch_releases(tmp_path):
    def meta(version):
        return dict(models=dict(raptor=("qwen3.5:4b-q4_K_M", "abc", version)))

    with closing(sqlite3.connect(tmp_path / "aux.sqlite")) as db:
        db.execute("CREATE TABLE work(id TEXT PRIMARY KEY,body TEXT,checksum TEXT)")
        cfg = Settings(_env_file=None, root=tmp_path)
        indexes.Build(db, cfg, None, None, meta("0.40.22")).cached(["raptor", "x"], lambda: "old")
        job = indexes.Build(db, cfg, None, None, meta("0.40.26"))
        assert job.cached(["raptor", "x"], lambda: pytest.fail("recomputed")) == "old"
        assert job.previous_hits == {"0.40.22": 1}


@pytest.mark.parametrize(
    "relation,inside,whole",
    [
        ("ally", "He said nothing", "Their allies came to her aid"),
        ("owns", "Harry sat down", "The owner kept it"),
        ("works_for", "Dudley saw fireworks", "She works there"),
        ("friend", "They met", "His girlfriend and their friendship"),
    ],
)
def test_relation_cues_match_word_starts_only(relation, inside, whole):
    cue = RELATION_CUES[relation]
    assert not re.search(cue, inside, re.I) and re.search(cue, whole, re.I)
