import os

import numpy as np
import pytest
from qdrant_client import QdrantClient
from test_chunks import Fake

from hp_rag.config import COLLECTIONS, Settings
from hp_rag.ingest import fixture, load
from hp_rag.models import BGE, CrossEncoder, Vector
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
@pytest.mark.parametrize("exp", list("ABCD"))
def test_server(tmp_path, monkeypatch, exp):
    cfg = Settings(root=tmp_path)
    v, ch = load(fixture(tmp_path))
    client = QdrantClient(url=os.environ["HP_TEST_SERVER"], timeout=20)
    assert client.info().version == "1.17.0"
    monkeypatch.setitem(
        COLLECTIONS, exp, "hp_test_fixture" if exp == "A" else "hp_test_fixture_" + exp
    )
    store = Store(tmp_path)
    report = ingest(client, store, Encoder(), Fake(), cfg, v, ch, exp)
    assert report["points"] == 14 and report["parents"] == 14
    assert report == ingest(client, store, None, None, cfg, v, ch, exp)
    assert inspect(client, Store(tmp_path), COLLECTIONS[exp], v)["points"] == 14
    assert set(client.get_collection(COLLECTIONS[exp]).payload_schema) >= {
        "book_id",
        "chapter_number",
        "parent_id",
    }


@pytest.mark.skipif(not os.getenv("HP_REAL_MODELS"), reason="requires pinned weights")
def test_real(tmp_path):
    cfg = Settings(root=tmp_path)
    model = BGE(cfg)
    texts = ["Mira opened the gate.", "Nova charted an island."]
    vectors = model.encode(texts)
    assert len(vectors) == 2 and vectors[0].sparse
    assert np.array_equal(model.encode(texts[:1])[0].dense, vectors[0].dense)
    scores = CrossEncoder(cfg).scores([["Who opened the gate?", t] for t in texts])
    assert 1 >= scores[0] > scores[1] >= 0
