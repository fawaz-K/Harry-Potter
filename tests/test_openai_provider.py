import json

import httpx
import openai
import pytest

from hp_rag.config import Settings
from hp_rag.gemini import QuotaError
from hp_rag.generation import Answer
from hp_rag.openai_provider import OpenAIModel
from hp_rag.query import Analysis


def test_openai_structured_output_and_quota(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    seen = []
    client_type = openai.OpenAI

    def respond(request):
        body = json.loads(request.content)
        seen.append(request)
        schema = body["text"]["format"]
        if schema["name"] == "Analysis":
            output = dict(
                original_query="Hello",
                standalone_query="Hello",
                action="direct",
                domain="conversational",
                retrieval_queries=[],
                clarification_question=None,
            )
        elif body["max_output_tokens"] == 300:
            output = dict(
                answer="A grounded answer.", citations=["E1"], insufficient_evidence=False
            )
        else:
            return httpx.Response(429, json={"error": {"code": "insufficient_quota"}})
        return httpx.Response(
            200,
            json=dict(
                status="completed",
                usage=dict(total_tokens=30),
                output=[
                    dict(
                        type="message",
                        role="assistant",
                        content=[dict(type="output_text", text=json.dumps(output))],
                    )
                ],
            ),
        )

    monkeypatch.setattr(
        openai,
        "OpenAI",
        lambda **kw: client_type(
            http_client=httpx.Client(transport=httpx.MockTransport(respond)), **kw
        ),
    )
    env = tmp_path / ".env"
    env.write_text("LLM_PROVIDER=openai\nOPENAI_API_KEY=private-test-key\n", encoding="utf-8")
    cfg = Settings(
        _env_file=env, root=tmp_path, openai_model="gpt-4.1-mini", rpm=30, daily_limit=100
    )
    assert cfg.llm_provider == "openai"
    assert "openai_api_key" not in cfg.model_dump()
    llm = OpenAIModel(cfg)
    try:
        assert llm.ask("Analyze", "Hello", Analysis).domain == "conversational"
        result = llm.ask("Answer", "evidence", Answer, flash=True, limit=300)
        assert result.citations == ["E1"]
        assert llm.ask("Answer", "evidence", Answer, flash=True, limit=300) == result
        assert llm.calls == len(seen) == 2 and llm.tokens == 60
        with pytest.raises(QuotaError):
            llm.ask("Answer", "evidence", Answer)
        assert llm.calls == len(seen) == 3
        request = seen[0]
        assert request.url == "https://api.openai.com/v1/responses"
        expected_key = request.headers["Authorization"] == "Bearer private-test-key"
        assert expected_key
        body = json.loads(request.content)
        assert body["model"] == "gpt-4.1-mini" and body["store"] is False
        schema = body["text"]["format"]
        assert schema["type"] == "json_schema" and schema["strict"] is True
        assert set(schema["schema"]["required"]) == set(Analysis.model_fields)
        scope = schema["schema"]["$defs"]["Scope"]
        assert set(scope["required"]) == {"book_ids", "chapter_numbers"}
        assert '"default"' not in json.dumps(schema["schema"])
        assert "private-test-key" not in str(llm.db.execute("SELECT * FROM cache").fetchall())
    finally:
        llm.client.close()
        llm.db.close()
