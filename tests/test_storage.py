import os

import numpy as np
import pytest
from qdrant_client import QdrantClient
from sample_books import fixture
from test_chunks import Fake

from hp_rag.config import Settings
from hp_rag.ingest import load
from hp_rag.models import BGE, CrossEncoder, Vector, release
from hp_rag.storage import Store, ingest, inspect


def unit(i):
    v = np.zeros(1024, dtype=np.float32)
    v[i] = 1
    return v


class Encoder(Fake):
    def encode(self, texts):
        return [Vector(unit(0), {"4": 1}, [unit(0)]) for t in texts]


def test_invalid():
    for args in (
        ([1], {}, [unit(0)]),
        (unit(0), {"1": 1, 1: 2}, [unit(0)]),
        (unit(0), {1: np.inf}, [unit(0)]),
        (unit(1), {}, []),
    ):
        with pytest.raises(ValueError):
            Vector(*args)


@pytest.mark.skipif(not os.getenv("HP_TEST_SERVER"), reason="requires isolated Qdrant")
def test_server(tmp_path, monkeypatch):
    cfg = Settings(root=tmp_path)
    v, ch = load(fixture(tmp_path))
    client = QdrantClient(url=os.environ["HP_TEST_SERVER"], timeout=20)
    assert client.info().version == "1.17.0"
    alias = "hp_test_fixture"
    monkeypatch.setattr("hp_rag.storage.COLLECTION", alias)
    store = Store(tmp_path)
    report = ingest(client, store, Encoder(), cfg, v, ch)
    assert report["points"] == 14 and report["parents"] == 14
    assert report == ingest(client, store, None, cfg, v, ch)
    assert inspect(client, store, report["build"], v, ch)["points"] == 14
    assert set(client.get_collection(alias).payload_schema) >= {
        "book_id",
        "chapter_number",
        "parent_id",
    }
    from hp_rag.migration import migrate, search_collection

    cfg.vector_storage = "fp16"
    candidate = migrate(client, cfg, report["build"], "fp16", report["points"], apply=True)
    assert candidate["verified"] == 14
    assert search_collection(client, cfg, report["build"]) == candidate["target"]
    assert client.count(alias, exact=True).count == 14


@pytest.mark.skipif(not os.getenv("HP_REAL_MODELS"), reason="requires pinned weights")
def test_real(tmp_path):
    cfg = Settings(root=tmp_path)
    model = BGE(cfg)
    texts = ["Mira opened the gate.", "Nova charted an island."]
    vectors = model.encode(texts)
    assert len(vectors) == 2 and vectors[0].sparse
    assert np.allclose(model.dense_only(texts), [v.dense for v in vectors], rtol=1e-4, atol=1e-5)
    assert np.array_equal(model.encode(texts[:1])[0].dense, vectors[0].dense)
    release(model)
    scores = CrossEncoder(cfg).scores([["Who opened the gate?", t] for t in texts])
    assert 1 >= scores[0] > scores[1] >= 0
