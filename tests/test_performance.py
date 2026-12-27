import sqlite3
from types import SimpleNamespace

import pytest
from test_workflow import create

from hp_rag.chat import Cache, ChatSession
from hp_rag.config import Settings
from hp_rag.graph import Compact
from hp_rag.performance import lease, run_batched
from hp_rag.query import Query
from hp_rag.retrieval import rerank
from hp_rag.routing import strategies


def settings(tmp_path, **kw):
    return Settings(_env_file=None, root=tmp_path, **kw)


def test_pair_reuse_across_sessions_and_precision(tmp_path):
    cfg = settings(tmp_path)
    calls = []

    def scores(pairs):
        calls.append(len(pairs))
        return [float(p[1]) for p in pairs]

    ranker = SimpleNamespace(execution=("cuda", False), cfg=cfg, scores=scores)

    def run(ps):
        session = ChatSession(None, ranker)
        session.disk = Cache(cfg)
        assert session.scores([["q", str(p)] for p in ps]) == ps

    run([1, 1, 2])
    run([2, 1, 3])
    ranker.execution = ("cuda", True)
    run([2, 1])
    assert calls == [2, 1, 2]


def test_cache_limits_and_corruption(tmp_path):
    disk = Cache(settings(tmp_path, cache_limit=2))
    disk.write({"a": 1, "b": 2, "c": 3})
    with sqlite3.connect(disk.path) as db:
        db.execute("UPDATE cache SET body='bad' WHERE k='b'")
    assert disk.read("abc") == {"c": 3}


@pytest.mark.parametrize(
    "profile,low,full,n",
    [
        ("accuracy", False, False, 30),
        ("balanced", False, False, 15),
        ("fast", False, False, 10),
        ("fast", True, False, 30),
        ("fast", False, True, 30),
    ],
)
def test_progressive(tmp_path, profile, low, full, n):
    cfg = settings(tmp_path, performance_profile=profile)
    q = Query(query_id="test", query="Where was Mira?", route="global")
    candidates = {
        str(i): dict(
            child=dict(original_text=str(i)),
            matches={"test": dict(rank=i + 1, ranks={"graph" if i == 29 else "hybrid": i + 1})},
        )
        for i in range(30)
    }
    seen = []

    def scores(pairs):
        seen.extend(p for _, p in pairs)
        return [0.95 if not low and p == "29" else 0.3 for _, p in pairs]

    selected = rerank(candidates, [q], SimpleNamespace(scores=scores), cfg=cfg, full=full)
    assert "29" in seen and len(set(seen)) == len(seen) == n
    assert len(selected) == 5


def test_routing_and_telemetry(tmp_path):
    cfg = settings(tmp_path, performance_profile="balanced", graph_enabled=True)
    q = "Who teaches Harry the Patronus Charm?"
    assert strategies(cfg, q) == ["hybrid"]
    assert "graph" in strategies(cfg, q, retry=True)
    cfg.strategy = "enabled"
    assert "graph" in strategies(cfg, q)
    result = create(tmp_path, performance_profile="fast").ask("Who carried the key?")
    assert result["verified"]
    assert result["performance"]["selected"] == result["performance"]["cited"] == ["hybrid"]


def test_queue_is_reentrant_and_cleans_up_on_error(tmp_path):
    cfg = settings(tmp_path)
    with pytest.raises(ValueError), lease(cfg), lease(cfg):
        raise ValueError
    with sqlite3.connect(tmp_path / "workloads.sqlite") as db:
        assert not db.execute("SELECT * FROM queue").fetchall()


def test_oom(monkeypatch, tmp_path):
    import sys

    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None))
    )
    adapter = SimpleNamespace(execution=("cuda", True), cfg=settings(tmp_path))
    sizes = []

    def call(size):
        sizes.append(size)
        if adapter.execution[0] == "cuda":
            raise RuntimeError("CUDA out of memory")
        return 123

    assert run_batched(adapter, "embed", call, 4) == 123
    assert sizes == [4, 2, 1, 1] and adapter.execution == ("cpu", False)


def test_compact_references_and_benchmark(tmp_path):
    data = dict(
        e=[dict(name=n, kind="character", description="friend") for n in ["Mira", "Hana"]],
        l=[dict(a=1, b=0, r="friend", q="Hana is Mira's friend")],
    )
    compact = Compact.model_validate(data)
    assert compact.expand().links[0].source == "Hana"
    compact.links[0].b = 2
    with pytest.raises(ValueError):
        compact.expand()
    cfg = settings(tmp_path, performance_profile="benchmark")
    assert cfg.cold_vectors and not cfg.persistent_cache and not cfg.adaptive


def test_replay_only_for_exact_verified_local_work(tmp_path):
    from test_workflow import Mock

    from hp_rag.providers import Providers

    def turn(thread, identity):
        cfg = settings(tmp_path, llm_provider="qwen", llm_fallbacks=[])
        model = Mock()
        model.identity = identity
        providers = Providers(cfg)
        providers.pool["qwen"] = model
        app = create(
            tmp_path,
            llm=providers,
            interactive=True,
            llm_provider="qwen",
            task_providers={},
            release_models=False,
            persistent_cache=True,
        )
        app.session.model.cfg = cfg
        app.session.ranker = SimpleNamespace(cfg=cfg, execution=("cpu", False), scores=model.scores)
        return app.ask("Who carried the key?", thread)

    original = turn("first", "version1")
    replay = turn("second", "version1")
    changed = turn("third", "version2")
    assert replay["verified"] and replay["sources"] == original["sources"]
    for stage in ("analysis", "search", "context", "assessment", "answer"):
        assert replay["performance"][stage + "_hits"] == 1
        assert stage + "_hits" not in changed["performance"]
    assert original["performance"]["searched"] == ["hybrid"]
    assert not replay["performance"].get("searched")


def test_gate_rejects_quality_loss_and_incomplete_pairs(tmp_path):
    import json
    import runpy
    from pathlib import Path

    compare = runpy.run_path(str(Path(__file__).parents[1] / "scripts/performance_gate.py"))[
        "compare"
    ]
    before, after = tmp_path / "before", tmp_path / "after"
    for path, seconds in [(before, 10), (after, 1)]:
        path.mkdir()
        meta = dict(
            cold_vectors=True,
            corpus="book",
            build="index",
            dataset="test",
            seed=1,
            question_ids=[1],
        )
        (path / "B.json").write_text(json.dumps(meta))
        row = dict(
            id=1,
            experiment="B",
            category="factual",
            seconds=seconds,
            stage_seconds=dict(rerank=seconds / 2),
            abstention_correct=True,
            filters_correct=True,
            domain_correct=True,
            citation_accuracy=1,
            citation_completeness=1,
        )
        row.update({"retrieval_recall@30": 1, "rerank_recall@5": 1})
        (path / "results.jsonl").write_text(json.dumps(row))
    assert not compare(before, after)["B"]["regressions"]
    for folder, mode in [(before, "fp32"), (after, "fp16")]:
        meta.update(
            config=dict(vector_storage=mode),
            vector_storage=mode,
            colbert_pool=0,
            source_hash="test",
            vector_collection=mode,
            collection_bytes=100 if mode == "fp32" else 60,
        )
        (folder / "B.json").write_text(json.dumps(meta))
        row = json.loads((folder / "results.jsonl").read_text())
        row.update(performance=dict(native_query_s=0.3), answer=mode, citations=[])
        (folder / "results.jsonl").write_text(json.dumps(row))
    report = compare(before, after, storage=True)["B"]
    assert report["manual_review_ids"] == [1] and report["candidate"]["bytes"] == 60
    row["rerank_recall@5"] = 0.98
    (after / "results.jsonl").write_text(json.dumps(row))
    assert compare(before, after)["B"]["regressions"] == ["rerank_recall@5"]
    meta["question_ids"].append(2)
    (after / "B.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Incomplete"):
        compare(before, after)


def test_parallel_fusion_preserves_scopes_and_origins(tmp_path):
    from test_auxiliary import Model, sources
    from test_auxiliary import settings as auxiliary_settings
    from test_storage import Encoder
    from test_workflow import Client

    from hp_rag.indexes import publish
    from hp_rag.query import Scope
    from hp_rag.retrieval import retrieve
    from hp_rag.routing import Auxiliary

    c = auxiliary_settings(tmp_path)
    m = Model()
    rows = sources()
    for kind in ("raptor", "graph"):
        publish(c, m, Encoder(), kind, "build", rows)
    queries = [
        Query(
            query_id=str(i),
            query="Summarize the relationship between Mira and Hana",
            route="filtered",
            filters=Scope(book_ids=[1]),
        )
        for i in range(2)
    ]

    def run(parallel):
        c.parallel_search = parallel
        aux = Auxiliary(c, m, "build")
        assert not aux.indexes
        return retrieve(Client(rows["0"][0]), "build", queries, Encoder(), auxiliary=aux)[0]

    result = run(True)
    assert result == run(False) and "3" not in result
    assert set(result["0"]["matches"]["0"]["ranks"]) == {"hybrid", "raptor", "graph"}
