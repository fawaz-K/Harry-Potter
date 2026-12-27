"""Regressions for the repository audit."""

from types import SimpleNamespace

import httpx
import pytest
from test_optimized import Planner
from test_workflow import create

from hp_rag import gemini, optimized
from hp_rag.config import Settings
from hp_rag.generation import Answer
from hp_rag.groq_provider import GroqModel
from hp_rag.optimized import Bundle, Support
from hp_rag.providers import Providers
from hp_rag.query import Query, Scope
from hp_rag.retrieval import lexical_ids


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
