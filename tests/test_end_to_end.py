"""Exercise production storage, models, StateGraph and source attribution without cloud calls."""

import os

import pytest
from qdrant_client import QdrantClient
from sample_books import fixture
from test_workflow import Mock

from hp_rag.config import Settings
from hp_rag.ingest import load
from hp_rag.models import BGE, CrossEncoder
from hp_rag.orchestration import Assistant
from hp_rag.storage import Store, ingest


@pytest.mark.skipif(
    not (os.getenv("HP_TEST_SERVER") and os.getenv("HP_REAL_MODELS")),
    reason="real model + server test",
)
def test_live_local_path(tmp_path, monkeypatch):
    cfg = Settings(root=tmp_path, gemini_enabled=False, release_models=True)
    client = QdrantClient(url=os.environ["HP_TEST_SERVER"])
    model = BGE(cfg)
    store = Store(tmp_path)
    v, ch = load(fixture(tmp_path))
    monkeypatch.setattr("hp_rag.storage.COLLECTION", "hp_test_real")
    report = ingest(client, store, model, cfg, v, ch)
    assert report["points"] == 14
    app = Assistant(cfg, ch, report["build"], client, store, model, Mock(), CrossEncoder(cfg))
    state = app.run("Who carried key 3 to the blue gate?", "smoke")
    assert state["verified"] and state["references"]
    assert len(state["selected"]) == 5
    assert (
        max(state["selected"].values(), key=lambda x: x["matches"]["one"]["score"])["child"][
            "book_id"
        ]
        == 3
    )
    assert any(r["book_id"] == 3 for r in state["context"])
