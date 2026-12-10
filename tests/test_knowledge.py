from test_retrieval import query
from test_storage import Encoder

from hp_rag.config import Settings
from hp_rag.knowledge import Confirm, Relations, Summary, graph, raptor, traverse


class Mock:
    def ask(self, instruction, data, schema, **kwargs):
        if schema == Summary:
            return Summary(summary="Navigation only")
        if schema == Confirm:
            return Confirm(supported=True)
        edge = dict(
            subject=dict(kind="character", name="Mira"),
            object=dict(kind="place", name="Luna"),
            predicate="visited",
            timing="past",
            uncertain=False,
        )
        return Relations(
            edges=[dict(edge, quote=quote) for quote in ("Mira visited Luna", "Mira invented Luna")]
        )


def test_lineage():
    leaves = [
        dict(
            child_id=str(i),
            original_text="Mira visited Luna.",
            start=i,
            source_id="a",
            book_id=1,
            chapter_number=1,
        )
        for i in range(3)
    ]
    edges = graph(leaves, Mock())
    assert len(edges) == 3 and edges[1]["start"] == 1
    q = query()
    q.query = "Where did Mira go?"
    assert traverse(edges, q, 2) == ["0", "1", "2"]
    q.filters.book_ids = [2]
    assert not traverse(edges, q, 2)
    root = raptor(leaves, Encoder(), Mock(), Settings())[-1]
    assert root["level"] == 1 and root["leaves"] == root["children"] == ["0", "1", "2"]
