import json
import threading

import httpx
import pytest

from hp_rag.config import Settings
from hp_rag.generation import Verification
from hp_rag.providers import LocalError, Ollama, Providers
from hp_rag.storage import build_id


def config(**kw):
    return Settings(_env_file=None, **kw)


def test_profiles(tmp_path):
    cfg = config(
        root=tmp_path,
        offline=True,
        llm_provider="qwen",
        llm_fallbacks=[],
        task_providers={"analysis": "ollama", "evaluation": "gemini", "answer": "openai"},
    )
    p = Providers(cfg)
    assert cfg.llm_provider == "qwen" and cfg.context_window == 4096
    assert p.for_task("analysis").model == cfg.ollama_model
    assert p.for_task("community").model == cfg.qwen_model
    for name in ("evaluation", "answer"):
        with pytest.raises(LocalError, match="Offline"):
            p.for_task(name)
    assert build_id(cfg, "corpus") == build_id(config(llm_provider="gemini"), "corpus")
    p.close()


def test_unsafe_ollama():
    with pytest.raises(ValueError, match="loopback"):
        Providers(config(llm_provider="qwen", ollama_url="http://127.0.0.1@example.com")).for_task("analysis")


def fake_model(replies, vram=10, remote=False):
    llm = Ollama(config(offline=True, allow_cpu_fallback=False), "qwen", threading.Semaphore())

    def transport(request):
        path = request.url.path.rsplit("/", 1)[-1]
        if path == "chat":
            body = json.loads(request.content)
            assert body["options"]["num_ctx"] == 4096 and not body["think"]
            assert body["messages"][0]["role"] in {"user", "system"}
            answer = replies.pop(0)
            return httpx.Response(
                200, json={"done": True, "message": {"content": answer}, "eval_count": 4}
            )
        return httpx.Response(
            200,
            json={
                "tags": {"models": [{"name": llm.model, "digest": "123"}]},
                "show": {
                    "capabilities": ["completion", "thinking"],
                    "model_info": {"format": "gguf"},
                    "remote_host": remote,
                },
                "version": {"version": "test"},
                "ps": {"models": [{"digest": "123", "size": 10, "size_vram": vram}]},
            }[path],
        )

    llm.client.close()
    llm.client = httpx.Client(
        transport=httpx.MockTransport(transport), base_url="http://localhost/api/"
    )
    return llm


def test_stream_retry_and_budget():
    m = fake_model(["oops", '{"supported":true}', "yes"])
    assert m.ask("verify", {}, Verification).supported
    assert (m.valid, m.invalid, m.calls) == (1, 1, 2)
    assert m.generate("hello", system="reply") == "yes"
    with pytest.raises(ValueError, match="budget"):
        m.generate("test " * 10000)


def test_offload_and_cloud_fail_closed():
    with pytest.raises(LocalError):
        fake_model(["yes"], vram=5).generate("hello")
    with pytest.raises(LocalError, match="Remote"):
        fake_model([], remote=True).generate("hello")


def test_periodic_unload(monkeypatch):
    m = fake_model(["one", "two"])
    m.cfg.unload_interval = 2
    calls = []
    monkeypatch.setattr(m, "unload", lambda: calls.append(m.calls))
    assert m.generate("hello") == "one" and not calls
    assert m.generate("hello") == "two" and calls == [2]


def test_offline_blocks_direct_sdk_calls(tmp_path):
    from hp_rag.gemini import Gemini
    from hp_rag.openai_provider import OpenAIModel

    for adapter in (Gemini, OpenAIModel):
        m = adapter(config(offline=True, root=tmp_path))
        try:
            with pytest.raises(ConnectionError, match="Offline"):
                m.connect()
            with pytest.raises(ConnectionError, match="Offline"):
                m.request(lambda: pytest.fail("network access"))
        finally:
            m.db.close()
