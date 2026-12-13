import os

import pytest
from qdrant_client import QdrantClient
from qdrant_client import models as m
from sample_books import fixture
from test_storage import Encoder, unit

from hp_rag.ingest import load
from hp_rag.models import Vector
from hp_rag.query import Analysis, Query, Scope, analyze, validate
from hp_rag.retrieval import rerank, retrieve, search
from hp_rag.storage import create


def query(i=1):
    return Query(
        query_id=str(i),
        query=f"In book 1 chapter 1 who arrived {i}?",
        route="filtered",
        filters=Scope(book_ids=[1], chapter_numbers=[1]),
    )


def test_routing(tmp_path):
    q = query()

    class LLM:
        calls = 0

        def ask(self, *args):
            self.calls += 1
            return Analysis(
                original_query=q.query,
                standalone_query=q.query,
                action="direct",
                domain="in_domain",
                retrieval_queries=[q],
            )

    llm = LLM()
    _, chapters = load(fixture(tmp_path))
    assert analyze(llm, q.query, [], chapters).action == "direct"
    q.filters = Scope()
    assert analyze(llm, q.query, [], chapters).action == "clarify" and llm.calls == 3


def test_series_search_keeps_wording_and_covers_all_books(tmp_path):
    _, chapters = load(fixture(tmp_path))
    text = "How did Mira develop throughout the seven books?"
    analysis = Analysis(
        original_query=text,
        standalone_query=text,
        action="direct",
        domain="in_domain",
        retrieval_queries=[Query(query_id="one", query=text, route="global")],
    )
    result = validate(analysis, text, chapters, [])
    assert result.action == "decompose" and len(result.retrieval_queries) == 4
    assert all(q.query == text and q.route == "filtered" for q in result.retrieval_queries)
    assert [b for q in result.retrieval_queries for b in q.filters.book_ids] == list(range(1, 8))


def test_multibook_reranking_keeps_best_hit_from_each_book():
    q = Query(query_id="pair", query="Who?", route="filtered", filters=Scope(book_ids=[1, 2]))
    candidates = {
        str(i): dict(
            child=dict(book_id=book, original_text="Mira"),
            matches={"pair": dict(rank=i)},
        )
        for i, book in enumerate([1, 1, 1, 2, 2], 1)
    }

    class Rank:
        def scores(self, pairs):
            return [0.9, 0.8, 0.7, 0.6, 0.5]

    selected = rerank(candidates, [q], Rank(), k=3)
    assert list(selected) == ["1", "2", "4"]
    assert selected["4"]["matches"]["pair"]["rerank"] == 3


@pytest.mark.skipif(not os.getenv("HP_TEST_SERVER"), reason="isolated server")
def test_rrf(tmp_path):
    client = QdrantClient(url=os.environ["HP_TEST_SERVER"])
    name = "hp_test_rrf"
    create(client, name)
    v = Encoder().encode(["x"])[0]
    # Point 1 wins dense and sparse, point 2 wins MaxSim. Point 3 is out of scope.
    points = []
    for i, (d, s, c, b) in enumerate([(0, 2, 1, 1), (1, 1, 0, 1), (0, 10, 0, 2)], 1):
        payload = dict(
            book_id=b,
            chapter_number=1,
            child_id=str(i),
            original_text=str(i),
            parent_id="same",
        )
        points.append(
            m.PointStruct(id=i, vector=Vector(unit(d), {4: s}, [unit(c)]).named(), payload=payload)
        )
    client.upsert(name, points, wait=True)
    hits, _ = search(client, name, query(), v)
    assert [p.id for p in hits] == [1, 2]
    assert [p.score for p in hits] == pytest.approx([2 / 61 + 1 / 62, 1 / 61 + 2 / 62])
    assert all(p.vector is None for p in hits)
    qs = [query(), query(2)]
    result, _ = retrieve(client, name, qs, Encoder())
    assert len(result) == 2 and len(result["1"]["matches"]) == 2

    class Rank:
        def scores(self, pairs):
            return [0.9, 0.5, 0.1, 0.8]

    kept = rerank(result, qs, Rank(), 1)
    assert list(kept["1"]["matches"]) == ["1"] and list(kept["2"]["matches"]) == ["2"]
