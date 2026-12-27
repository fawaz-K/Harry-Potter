from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from qdrant_client import QdrantClient
from qdrant_client import models as m
from test_auxiliary import Model, settings, sources
from test_retrieval import query
from test_storage import Encoder, unit

from hp_rag.chat import Cache
from hp_rag.indexes import publish, read
from hp_rag.maintenance import maintain, trim_vectors, usage
from hp_rag.migration import migrate, search_collection
from hp_rag.models import BGE, Vector
from hp_rag.retrieval import search
from hp_rag.storage import create


def point(i, book=1):
    return m.PointStruct(
        id=i,
        payload=dict(child_id=str(i), book_id=book, chapter_number=1, parent_id="fixture"),
        vector=Vector(unit(0), {4: float(100 - i)}, [unit(int(i != 2))]).named(),
    )


@pytest.mark.parametrize("variant", ["fp16", "colbert16"])
def test_copy_preserves_source_and_validates_resume(tmp_path, variant):
    cfg = settings(tmp_path)
    cfg.vector_storage = variant
    with closing(QdrantClient(":memory:")) as client:
        create(client, "source")
        client.upsert("source", [point(1), point(2)])
        client.update_collection_aliases(
            [
                m.CreateAliasOperation(
                    create_alias=m.CreateAlias(alias_name="published", collection_name="source")
                )
            ]
        )
        target = "source__" + variant
        assert migrate(client, cfg, "source", variant, 2)[
            "dry_run"
        ] and not client.collection_exists(target)
        with pytest.raises(ValueError, match="Missing"):
            search_collection(client, cfg, "source")
        create(client, target, variant=variant, source="source")
        client.upsert(target, [point(1)])
        report = migrate(client, cfg, "source", variant, 2, apply=True)
        assert report["copied"] == 1 and report["verified"] == 2
        assert search_collection(client, cfg, "source") == target
        assert migrate(client, cfg, "source", variant, 2, apply=True)["copied"] == 0
        assert client.get_aliases().aliases[0].collection_name == "source"
        assert client.count("source").count == 2
        assert client.get_collection("source").config.params.vectors["colbert"].datatype is None
        client.upsert(target, [point(2, book=2)])
        with pytest.raises(ValueError, match="identity"):
            migrate(client, cfg, "source", variant, 2, apply=True)
        with pytest.raises(ValueError, match="incomplete"):
            search_collection(client, cfg, "source")


def test_shortlist_and_scope():
    with closing(QdrantClient(":memory:")) as client:
        create(client, "src")
        client.upsert("src", [point(1), point(2), point(3, book=2)])
        hits, _ = search(client, "src", query(), Encoder().encode(["x"])[0], colbert_pool=30)
        assert [p.id for p in hits] == [2, 1]


def test_shortlist_excludes_a_colbert_only_winner():
    with closing(QdrantClient(":memory:")) as client:
        create(client, "src")
        rows = [point(i) for i in range(3, 34)]
        rows[-1].vector = Vector(unit(1), {4: 0.001}, [unit(0)]).named()
        client.upsert("src", rows)
        hits, _ = search(client, "src", query(), Encoder().encode(["x"])[0], colbert_pool=30)
        assert len(hits) == 30 and all(p.id != 33 for p in hits)


def test_unowned_collection_cannot_be_reused(tmp_path):
    with closing(QdrantClient(":memory:")) as client:
        create(client, "source")
        client.upsert("source", [point(1)])
        create(client, "source__fp16")
        with pytest.raises(ValueError, match="unowned"):
            migrate(client, settings(tmp_path), "source", "fp16", 1, apply=True)
        assert client.count("source__fp16").count == 0


def test_storage_endpoint(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from hp_rag import web

    cfg = settings(tmp_path)
    cfg.qdrant_storage = tmp_path / "collections"
    monkeypatch.setattr(web, "Settings", lambda: cfg)
    report = web.storage_report()
    assert report["storage"] == "fp32" and report["limits_mb"]["scores"] == 256
    assert "root" not in report and "config" not in report


def test_cache_lru_and_byte_limits(tmp_path):
    cfg = settings(tmp_path)
    cfg.cache_limit = 2
    cfg.score_cache_mb = 0
    cfg.result_cache_mb = 1
    cache = Cache(cfg)
    cache.write({"a": 1, "b": 2})
    cache.read(["a"])
    cache.write({"c": 3})
    cache.write({"d": 4}, "score")
    cache.write({"e": "x" * 2**20})
    assert cache.read("abcde") == {"a": 1, "c": 3}


def test_only_disposable_arrays(tmp_path):
    cfg = settings(tmp_path)
    folder = cfg.root / "vectors"
    folder.mkdir()
    array = folder / ("a" * 64 + ".npz")
    array.write_bytes(b"123")
    other = folder / "other.npz"
    other.write_bytes(b"keep")
    assert maintain(cfg, "vectors")["evictions"] == 1 and array.exists()
    assert trim_vectors(folder, 0, apply=True)["after"] == 0 and other.exists()
    assert usage(cfg)["bytes"]["vectors"] == 4


def test_dense_only(tmp_path):
    cfg = settings(tmp_path)
    adapter = BGE(cfg)
    adapter.tokenizer = lambda t: dict(input_ids=[1])
    adapter.execution = ("cpu", False)

    def encode(texts, **kw):
        assert kw["return_dense"] and not kw["return_sparse"] and not kw["return_colbert_vecs"]
        return dict(dense_vecs=[unit(0) for _ in texts])

    adapter.model = SimpleNamespace(encode=encode)
    assert np.array_equal(adapter.dense_only(["text"])[0], unit(0))
    assert not list(adapter.folder.iterdir())


def test_legacy_compaction(tmp_path):
    cfg = settings(tmp_path)
    cfg.compress_auxiliary = False
    llm = Model()
    old = publish(cfg, llm, Encoder(), "graph", "build", sources())
    assert maintain(cfg, "auxiliary")["uncompressed"] > 0
    result = maintain(cfg, "auxiliary", True)
    assert Path(result["backup"]).is_file() and result["changed"] > 0
    assert read(cfg, llm, "graph", "build")["_snapshot"] == old["id"]
    cfg.compress_auxiliary = True
    assert publish(cfg, llm, Encoder(), "graph", "build", sources())["new"] == 0


def test_retention(tmp_path):
    from test_workflow import create as app

    from hp_rag.conversation import saver

    cfg = settings(tmp_path)
    cfg.retain_checkpoints = 1
    checkpoint = saver(cfg)
    assistant = app(tmp_path, checkpoint=checkpoint)
    for thread in ["first", "second"]:
        assert assistant.run("Who carried the key?", thread)["verified"]
    checkpoint.conn.close()
    plan = maintain(cfg, "threads")
    assert plan["expired"] > 0
    result = maintain(cfg, "threads", True)
    assert result["changed"] == plan["expired"]
    checkpoint = saver(cfg)
    try:
        assert checkpoint.conn.execute("SELECT count(*) FROM checkpoints").fetchone()[0] == 2
        for thread in ["first", "second"]:
            assert len(app(tmp_path, checkpoint=checkpoint).run("Hello", thread)["history"]) == 2
    finally:
        checkpoint.conn.close()
