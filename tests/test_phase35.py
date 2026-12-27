import sqlite3

from hp_rag.graph import prepare
from hp_rag.query import Query, Scope
from hp_rag.retrieval import lexical_ids


def test_opening_search_scoped():
    db = sqlite3.connect(":memory:")
    db.execute(
        "CREATE VIRTUAL TABLE passages USING fts5(text,id UNINDEXED,book UNINDEXED,chapter UNINDEXED,pos UNINDEXED)"
    )
    db.executemany(
        "INSERT INTO passages VALUES(?,?,?,?,?)",
        [("memo", "other", 1, 1, 0), ("memo", "later", 2, 2, 0), ("A desk", "first", 2, 1, 0)],
    )
    q = Query(
        query="Opening of book 2: memo?",
        query_id="q",
        route="filtered",
        filters=Scope(book_ids=[2]),
    )
    assert lexical_ids(db, q) == ["first", "later"]
    db.close()


def test_name_expansion_preserves_ambiguity():
    graph = dict(
        nodes={},
        edges={},
        entities={
            str(i): dict(kind="character", names=[n])
            for i, n in enumerate(["Mira Hill", "Sam Wood", "Sam Lake"])
        },
    )
    _, aliases = prepare(graph)
    assert any(a == "mira" for _, _, a in aliases["mira"])
    assert not any(a == "sam" for _, _, a in aliases["sam"])
