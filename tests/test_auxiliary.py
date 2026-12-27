import sqlite3

import pytest
from test_storage import Encoder, unit

from hp_rag.config import Settings
from hp_rag.graph import Entity, Extraction, Link, identity, resolve, search
from hp_rag.indexes import publish, read, validate
from hp_rag.query import Query, Scope
from hp_rag.routing import Auxiliary, strategies


class Model:
    calls = 0

    def for_task(self, name):
        return self

    def count(self, text):
        return len(text) // 3

    def ask(self, instruction, data, schema, **kw):
        self.calls += 1
        if schema == Extraction:
            return extract(*data["text"].replace(".", "").split(" teaches "))
        return schema(summary="Mira teaches.")


def extract(a, b):
    return Extraction(
        entities=[Entity(name=n, kind="character", description="student") for n in (a, b)],
        links=[Link(source=a, target=b, relation="teaches", quote=f"{a} teaches {b}.")],
    )


def sources():
    return {
        str(i): (
            dict(
                book_id=1 if i < 3 else 2,
                book_title="Book",
                chapter_title="School",
                source_id="b1:c1" if i < 3 else "b2:c1",
                chapter_number=1,
                child_id=str(i),
                start=i * 100,
                original_text=text,
            ),
            unit(0),
        )
        for i, text in enumerate(
            ["Mira teaches Hana.", "Hana teaches Nova.", "Nova teaches Ella.", "Mira teaches John."]
        )
    }


def settings(root):
    return Settings(
        root=root, _env_file=None, cluster_size=2, raptor_enabled=True, graph_enabled=True
    )


def test_checkpoint_provenance_and_fusion(tmp_path):
    c = settings(tmp_path)
    m = Model()
    rows = sources()
    for kind in ("raptor", "graph"):
        report = publish(c, m, Encoder(), kind, "build", rows)
        assert report["nodes"]
        calls = m.calls
        again = publish(c, m, Encoder(), kind, "build", rows)
        assert again["id"] == report["id"] and again["new"] == 0 and m.calls == calls
    aux = Auxiliary(c, m, "build")
    tree = aux.indexes["raptor"]
    assert max(x["level"] for x in tree["nodes"].values()) == 2
    q = Query(
        query_id="q",
        query="Summarize connections between Mira and Nova",
        route="filtered",
        filters=Scope(book_ids=[1]),
    )
    assert {k for k, _ in search(aux.indexes["graph"], q, unit(0), c)[:2]} == {"0", "1"}
    results = {"0": dict(child=rows["0"][0], matches={"q": dict(rank=1, rrf=0.02)})}
    aux.fuse(results, q, unit(0), q.query)
    assert set(results) <= {"0", "1", "2"}
    match = results["0"]["matches"]["q"]
    assert set(match["ranks"]) == {"raptor", "graph", "hybrid"}
    assert match["rrf"] == 0.02
    assert all(row["child"] == rows[key][0] for key, row in results.items())
    next(iter(tree["nodes"].values()))["refs"] = ["unknown"]
    with pytest.raises(ValueError):
        validate(tree)
    c.tree_depth = 2
    with pytest.raises(ValueError, match="compatible"):
        read(c, m, "raptor", "build")


def test_patch_upgrade_reuses_only_matching_extractions(tmp_path, monkeypatch):
    from hp_rag import indexes

    cfg, model, rows = settings(tmp_path), Model(), sources()
    original = indexes.signature
    version, weights = "0.40.22", "unchanged"

    def signature(cfg, llm, kind):
        meta = original(cfg, llm, kind)
        meta["models"] = {k: ("qwen3.5:4b-q4_K_M", weights, version) for k in meta["models"]}
        return meta

    monkeypatch.setattr(indexes, "signature", signature)
    tree = publish(cfg, model, Encoder(), "raptor", "build", rows)
    publish(cfg, model, Encoder(), "graph", "build", rows)
    version = "0.40.25"
    assert indexes.active_id(cfg, model, "raptor", "build") == tree["id"]
    assert read(cfg, model, "raptor", "build")["_snapshot"] == tree["id"]
    assert indexes.active_id(cfg, model, "graph", "build") is None
    publish(cfg, model, Encoder(), "graph", "build", rows)
    graph = read(cfg, model, "graph", "build")
    assert sum(graph["previous_checkpoints"].values()) >= len(rows)
    assert graph["meta"]["models"]["extraction"][2] == version
    weights = "different"
    assert indexes.active_id(cfg, model, "raptor", "build") is None
    assert publish(cfg, model, Encoder(), "graph", "build", rows)["reused"] == 0


def test_resume_after_interruption(tmp_path):
    c = settings(tmp_path)

    class Failure(Model):
        def ask(self, *a, **kw):
            if self.calls:
                raise TimeoutError()
            return super().ask(*a, **kw)

    with pytest.raises(TimeoutError):
        publish(c, Failure(), Encoder(), "graph", "build", sources())
    with pytest.raises(ValueError):
        read(c, Model(), "graph", "build")
    assert publish(c, Model(), Encoder(), "graph", "build", sources())["reused"] >= 1
    with sqlite3.connect(tmp_path / "auxiliary.sqlite") as db:
        db.execute("UPDATE snapshots SET body='broken'")
    with pytest.raises(ValueError):
        read(c, Model(), "graph", "build")


def test_entity_guard():
    rows = sources()
    ex = extract("Mira", "Hana")
    ex.links[0].quote = "Mira owns Hana."
    _, edges, rejected = resolve(rows, {"0": ex})
    assert not edges and rejected
    m = ex.entities[0]
    assert identity(m, rows["0"][0]) != identity(m, rows["3"][0])
    assert identity(m, rows["0"][0]) != identity(
        m.model_copy(update={"name": "Miri"}), rows["0"][0]
    )


def test_routing(tmp_path):
    c = settings(tmp_path)
    assert strategies(c, "What color was the hat?") == ["hybrid"]
    assert strategies(c, "How did she develop across the series?") == ["hybrid", "raptor"]
    assert strategies(c, "Who taught Mira?") == ["hybrid", "graph"]
    c.raptor_enabled = c.graph_enabled = False
    assert strategies(c, "Summarize their friendship") == ["hybrid"]


def test_public_answer_contains_only_cited_evidence(tmp_path):
    from test_workflow import create

    app = create(tmp_path)
    result = app.ask("Who carried the key?", include_evidence=True)
    assert result["verified"]
    assert result["citations"] == [e["id"] for e in result["evidence"]]
    assert "evidence" not in app.ask("Hello", result["thread"])
    app.llm.supported = False
    failed = app.ask("Which key?", include_evidence=True)
    assert not failed["verified"] and failed["evidence"] == []
