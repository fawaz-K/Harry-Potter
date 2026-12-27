import sqlite3
from types import SimpleNamespace

from hp_rag.claims import accusation_only
from hp_rag.generation import conflicting_actions
from hp_rag.graph import prepare
from hp_rag.query import Query, Scope, literal_plan
from hp_rag.retrieval import lexical_ids


def test_dialogue_alone_cannot_establish_a_crime():
    assert accusation_only("“You killed them,” he shouted.", "Mira killed them.")
    assert not accusation_only("“You killed them,” he shouted.", "Mira is his guardian.")
    assert not accusation_only("Mira attacked the guard.", "Mira attacked the guard.")


def test_reversed_statement():
    assert conflicting_actions("Mira did not murder Sam Wood. Mira killed Wood.")
    assert not conflicting_actions("Mira was accused of killing Wood. Mira never killed Wood.")
    assert not conflicting_actions("Mira did not murder Sam Wood. John killed Wood.")


def test_literal_recovery():
    chapters = [
        SimpleNamespace(book_id=i, chapter_number=1, book_title=f"Title {i}", chapter_title="Intro")
        for i in [1, 2]
    ]
    assert literal_plan("Where did he go?", [], chapters) is None
    assert literal_plan("Where did he go in book 8?", [], chapters) is None
    plan = literal_plan(
        "What did he read?",
        [dict(user="Who was alone at the start of book 2?", assistant="Someone in book 1.")],
        chapters,
    )
    assert plan.retrieval_queries[0].filters.book_ids == [2]
    plan = literal_plan("Compare openings of books 1 and 2.", [], chapters)
    assert [q.filters.book_ids for q in plan.retrieval_queries] == [[1], [2]]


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
