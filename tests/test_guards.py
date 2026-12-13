import asyncio
import hashlib
import json
import os
import time
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from sample_books import fixture
from test_storage import Encoder
from test_workflow import Mock, create

from hp_rag.config import Settings
from hp_rag.evaluation import grade
from hp_rag.gemini import Gemini, QuotaError
from hp_rag.generation import Verdict
from hp_rag.ingest import load
from hp_rag.orchestration import Bridge


def test_epub(tmp_path):
    path = fixture(tmp_path)
    data = json.loads(path.read_text())
    epub = tmp_path / "one.epub"
    with ZipFile(epub, "w") as z:
        z.writestr(
            "META-INF/container.xml", '<container><rootfile full-path="OPS/book.opf"/></container>'
        )
        z.writestr(
            "OPS/book.opf",
            '<package><manifest><item id="a" href="one.xhtml"/></manifest><spine><itemref idref="a"/></spine></package>',
        )
        z.writestr(
            "OPS/one.xhtml",
            "<html><body><h1>## The Gate</h1><p>“Élan!”</p><h1>## The Observatory</h1><p>A <em>second</em> star.</p></body></html>",
        )
    data["books"][0].update(path=epub.name, sha256=hashlib.sha256(epub.read_bytes()).hexdigest())
    path.write_text(json.dumps(data))
    _, chapters = load(path)
    assert chapters[0].text == "“Élan!”" and chapters[1].text == "A second star."


def test_transient_quota(tmp_path, monkeypatch):
    g = Gemini(Settings(root=tmp_path, rpm=50))
    sleeps = []
    # Patch the adapter clock only. Third-party background threads also use time.sleep.
    monkeypatch.setattr("hp_rag.gemini.time", SimpleNamespace(time=time.time, sleep=sleeps.append))

    class Limited(Exception):
        code = 429

    def throw():
        raise Limited("minute")

    with pytest.raises(QuotaError):
        g.request(throw)
    assert len(sleeps) == 3 and g.calls == 4
    with pytest.raises(QuotaError):
        g.request(lambda: (_ for _ in ()).throw(Limited("per_day")))
    assert g.calls == 5


def test_sdk_disabled_and_cache(tmp_path, monkeypatch):
    from google import genai

    calls = []

    class API:
        def get(self, model):
            calls.append(model)
            return SimpleNamespace(name="models/" + model, supported_actions=["generateContent"])

        def generate_content(self, **kwargs):
            calls.append(kwargs["model"])
            return SimpleNamespace(
                text='{"supported":true}', usage_metadata=SimpleNamespace(total_token_count=10)
            )

        def count_tokens(self, **kwargs):
            calls.append(kwargs["model"])
            return SimpleNamespace(total_tokens=5)

    monkeypatch.setattr(genai, "Client", lambda **kw: SimpleNamespace(models=API()))
    cfg = Settings(root=tmp_path, gemini_enabled=True, gemini_api_key="synthetic-test-only", rpm=20)
    assert "synthetic-test-only" not in cfg.model_dump_json()
    g = Gemini(cfg)
    for _ in range(2):
        assert g.ask("verify", {}, Verdict).supported
        assert g.count("count me") == 5
    assert calls[-2:] == [cfg.gemini_lite, cfg.gemini_flash] and len(calls) == 4


def test_verified_hop(tmp_path):
    class Hop(Mock):
        bridged = False

        def ask(self, instruction, data, schema, **kwargs):
            if schema == Verdict and not self.bridged:
                return Verdict(
                    supported=False,
                    missing=["place"],
                    follow_up="Where did Mira go?",
                    basis_ids=[data["evidence"][0]["id"]],
                )
            if schema == Bridge:
                self.bridged = True
                return Bridge(supported=True)
            return super().ask(instruction, data, schema, **kwargs)

    app = create(tmp_path, llm=Hop())
    result = app.run("Who carried a key, and where?", "hop")
    assert result["verified"] and result["hops"] == 2 and app.llm.bridged


def test_ragas_with_mock_judge():
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    pytest.importorskip("ragas")

    class Judge:
        def ask(self, task, data, schema, **kwargs):
            claim = dict(statement="Mira.", reason="quoted")
            return schema.model_validate(
                {
                    "StatementGeneratorOutput": dict(statements=["Mira."]),
                    "NLIStatementOutput": dict(statements=[dict(claim, verdict=1)]),
                    "AnswerRelevanceOutput": dict(question="Who?", noncommittal=0),
                    "ClassificationWithReason": dict(TP=[claim], FP=[], FN=[]),
                }[schema.__name__]
            )

    values = asyncio.run(
        grade(
            Judge(),
            Encoder(),
            dict(question="Who?", reference="Mira."),
            "Mira.",
            [dict(text="Mira.")],
        )
    )
    assert all(v == pytest.approx(1.0) for v in values.values())
