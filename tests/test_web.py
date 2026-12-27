"""Use the real graph and the existing small, deterministic storage fixture."""

import asyncio
import json
from contextlib import contextmanager
from uuid import uuid4

import httpx
import pytest
from test_workflow import Client, create

from hp_rag.tracing import Trace

pytest.importorskip("fastapi")
from hp_rag import web  # noqa: E402


def test_stream_only_decodes_answer():
    events = []
    trace = Trace("request", "thread", events.append, "qwen", "local")
    trace.start("generate")
    for piece in [
        '{"citations":["secret"],',
        '"answer":"a',
        "\\n",
        'b","insufficient_evidence":false}',
    ]:
        trace.token(piece)
    drafts = [e["metadata"]["draft"] for e in events if e["event"] == "answer_token"]
    assert drafts[0] == "a" and drafts[-1] == "a\nb"
    assert "secret" not in str(events)
    assert trace.first is not None


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setattr(web, "isolated_turn", web.run_turn)
    monkeypatch.setenv("LLM_PROVIDER", "qwen")
    monkeypatch.setenv("TASK_PROVIDERS", "{}")
    monkeypatch.setenv("OFFLINE", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "test-only-private-value")
    monkeypatch.setenv("RAPTOR_ENABLED", "false")
    monkeypatch.setenv("GRAPH_ENABLED", "false")


def request(payload=None):
    async def send():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=web.app), base_url="http://localhost"
        ) as client:
            if payload is None:
                return await client.get("/api/config")
            return await client.post("/api/chat", json=payload)

    return asyncio.run(send())


def read_events(response):
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    return [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]


def test_profiles_and_validation(local, monkeypatch):
    res = request()
    assert res.json()["default"] == "qwen"
    assert not res.json()["profiles"]["gemini"]["enabled"]
    assert "test-only-private-value" not in res.text
    body = dict(question="Hello", provider="gemini", conversation_id=str(uuid4()))
    assert request(body).status_code == 400
    assert request(body | dict(question=" ")).status_code == 422
    assert request(body | dict(provider="untrusted")).status_code == 422
    with web.worker:
        assert request(body | dict(provider="qwen")).status_code == 409
    cfg = web.settings(web.Turn(**(body | dict(provider="ollama", strategy="both"))))
    assert cfg.provider_for("answer") == "ollama"
    assert cfg.strategy == "enabled" and cfg.raptor_enabled and cfg.graph_enabled
    monkeypatch.setenv("GRAPH_ENABLED", "true")
    cfg = web.settings(web.Turn(**(body | dict(provider="ollama"))))
    assert cfg.provider_for("extraction") == "qwen"
    assert cfg.provider_for("answer") == "ollama"


def test_graph_events_memory_and_sources(tmp_path, monkeypatch, local):
    app = create(tmp_path, interactive=True)

    @contextmanager
    def session(*a, **kw):
        yield app

    monkeypatch.setattr(web, "open_assistant", session)
    thread = str(uuid4())
    body = dict(question="Who carried the key?", conversation_id=thread, provider="qwen")
    events = read_events(request(body))
    assert events[0]["event"] == "pipeline_started"
    assert {e["conversation_id"] for e in events} == {thread}
    assert len({e["request_id"] for e in events}) == 1
    assert events[-1]["event"] == "pipeline_completed"
    summary = events[-1]["metadata"]["summary"]
    assert (
        summary["passages"] == 1 and summary["rerank"] > 0 and summary["strategies"] == ["hybrid"]
    )
    result = events[-1]["metadata"]["result"]
    counts = next(
        e["metadata"] for e in events if e["stage"] == "aggregate" and e["status"] == "completed"
    )
    assert counts["branch_hits"] == 1 and counts["duplicates"] == 0
    assert result["verified"] and result["sources"][0]["id"] == result["evidence"][0]["id"]
    completed = [e["stage"] for e in events if e["event"] == "stage_completed"]
    assert completed == [
        "question",
        "analyze",
        "route",
        "encode",
        "hybrid",
        "aggregate",
        "retrieve",
        "rerank",
        "optimize",
        "assess",
        "generate",
        "verify",
        "finish",
    ]
    assert {e["stage"] for e in events if e["status"] == "skipped"} == {
        "raptor",
        "graph",
        "correct",
    }
    follow = read_events(request(body | dict(question="Hello")))
    assert events[0]["request_id"] != follow[0]["request_id"]
    assert any(e["stage"] == "retrieve" and e["status"] == "skipped" for e in follow)
    state = app.graph.get_state({"configurable": {"thread_id": "web-" + thread}})
    assert len(state.values["history"]) == 2
    app.llm.supported = False
    retry = read_events(request(body))
    assert any(e["stage"] == "correct" and e["status"] == "completed" for e in retry)
    assert retry[-1]["metadata"]["result"]["insufficient_evidence"]


def test_safe_failure(tmp_path, local, monkeypatch):
    @contextmanager
    def broken(*a, **kw):
        app = create(tmp_path)

        def fail(*a, **kw):
            raise RuntimeError("private data")

        monkeypatch.setattr(Client, "query_points", fail)
        yield app

    monkeypatch.setattr(web, "open_assistant", broken)
    events = read_events(
        request(
            dict(question="Who carried the key?", conversation_id=str(uuid4()), provider="qwen")
        )
    )
    assert events[-1]["event"] == "pipeline_failed"
    assert "private data" not in str(events)
    assert any(e["stage"] == "hybrid" and e["status"] == "failed" for e in events)


def test_colab_retrieves_without_generation(tmp_path, local, monkeypatch):
    from sample_books import fixture

    fixture(tmp_path / "corpus")
    monkeypatch.setenv("ROOT", str(tmp_path))
    monkeypatch.setenv("OFFLINE", "false")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("TASK_PROVIDERS", '{"answer":"gemini"}')
    monkeypatch.setattr(web, "open_assistant", lambda **kw: pytest.fail("Unexpected generation"))
    body = dict(
        question="Compare the opening settings of books 1 and 5.",
        conversation_id=str(uuid4()),
        provider="colab",
    )
    cfg = web.settings(web.Turn(**body))
    assert cfg.offline and cfg.task_providers == {} and cfg.llm_provider == "qwen"
    events = read_events(request(body))
    assert events[-1]["event"] == "pipeline_completed"
    assert not events[-1]["metadata"]["result"]["verified"]
    assert [e["status"] for e in events if e["stage"] == "generate"] == ["skipped"]
    rows = next(
        e["metadata"]["passages"]
        for e in events
        if e["stage"] == "optimize" and e["status"] == "completed"
    )
    assert [row["source_id"] for row in rows] == ["b1:c1", "b5:c1"]
    assert "test-only-private-value" not in str(events)


def test_unexpected_worker_exit(local, monkeypatch):
    monkeypatch.setattr(web, "isolated_turn", lambda *args: None)
    events = read_events(
        request(dict(question="Hello", conversation_id=str(uuid4()), provider="qwen"))
    )
    assert events[-1]["event"] == "pipeline_failed"
    assert events[-1]["metadata"]["result"]["failure"] == "WorkerError"
    assert len({e["request_id"] for e in events}) == 1
    assert not web.worker.locked()


def test_concurrent_native_queries(local):
    from threading import Barrier
    from types import SimpleNamespace

    from test_storage import Encoder

    from hp_rag.query import Query
    from hp_rag.retrieval import retrieve

    barrier = Barrier(2, timeout=10)

    class Concurrent:
        def query_points(self, **kw):
            assert {p.using for p in kw["prefetch"]} == {"dense", "sparse", "colbert"}
            barrier.wait()
            return SimpleNamespace(points=[])

    events = []
    queries = [Query(query_id=k, query=k, route="global") for k in ("one", "two")]
    with Trace("request", "thread", events.append, "qwen", "local").bind():
        retrieve(Concurrent(), "test", queries, Encoder())
    operations = [e for e in events if e["stage"] == "hybrid"]
    assert [e["event"] for e in operations] == [
        "stage_started",
        "query_started",
        "query_started",
        "query_results",
        "query_results",
        "stage_completed",
    ]
    assert {e["metadata"]["query"] for e in operations[1:3]} == {"one", "two"}


def test_speech(local, monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-only-voice-key")
    calls = []
    status = 200

    def post(url, **kwargs):
        calls.append(kwargs["json"]["text"])
        return httpx.Response(status, content=b"mp3", request=httpx.Request("POST", url))

    monkeypatch.setattr(web.httpx, "post", post)

    def speak(**headers):
        async def send():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=web.app), base_url="http://localhost"
            ) as client:
                return await client.post("/api/speech", json={"text": "Hello"}, headers=headers)

        return asyncio.run(send())

    assert speak().status_code == 400 and not calls  # OFFLINE=true makes no upstream call
    monkeypatch.setenv("OFFLINE", "false")
    assert request().json()["speech"] and "test-only-voice-key" not in request().text
    assert speak(**{"sec-fetch-site": "cross-site"}).status_code == 403 and not calls
    res = speak()
    assert res.content == b"mp3" and res.headers["content-type"] == "audio/mpeg"
    status = 401
    res = speak()
    assert res.status_code == 502 and "test-only-voice-key" not in res.text


def test_transcribe(local, monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-only-voice-key")
    monkeypatch.setattr(web, "MAX_AUDIO", 8)
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs["files"]["file"][1])
        return httpx.Response(200, json={"text": " Who? "}, request=httpx.Request("POST", url))

    monkeypatch.setattr(web.httpx, "post", post)

    def send(body=b"sound", kind="audio/webm", **headers):
        async def run():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=web.app), base_url="http://localhost"
            ) as client:
                return await client.post(
                    "/api/transcribe", content=body, headers={"content-type": kind, **headers}
                )

        return asyncio.run(run())

    assert send().status_code == 400  # OFFLINE=true
    monkeypatch.setenv("OFFLINE", "false")
    assert send(**{"sec-fetch-site": "cross-site"}).status_code == 403
    assert send(kind="text/plain").status_code == 415
    assert send(body=b"").status_code == 400
    assert send(body=b"x" * 9).status_code == 413
    assert not calls
    assert send().json() == {"text": "Who?"} and calls == [b"sound"]
