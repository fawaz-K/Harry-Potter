from types import SimpleNamespace

from hp_rag import claims
from hp_rag.facets import correct, negation_conflict, prioritize


def test_repair_only_reads_missing_part(monkeypatch):
    analysis = dict(
        standalone_query="Who is Mira and what happened to her?",
        retrieval_queries=[
            dict(query_id="first", query="Who is Mira?"),
            dict(query_id="last", query="What ultimately happened to Mira?"),
        ],
    )
    evidence = [
        dict(id=str(n), text="Mira", anchors={"x": {"matches": {key: {"score": 1}}}})
        for n, key in enumerate(("first", "last"))
    ]

    def draft(llm, cfg, question, topics, rows, instruction):
        assert question == "What ultimately happened to Mira?"
        assert [row["id"] for row in rows] == ["1"]
        return [{"passage": "1", "part": 1}]

    monkeypatch.setattr(claims, "_draft", draft)
    assert claims.by_part(
        None, None, analysis, evidence, ["What ultimately happened to Mira?"]
    ) == [dict(passage="1", part=2)]


def test_full_anchor_includes_last_sentence():
    from hp_rag.context import optimize

    text = "A scene. " * 100 + "The spell failed."
    child = dict(source_id="b1:c1", parent_id="p", start=0, end=len(text), original_text=text)
    parent = dict(
        child,
        source_hash="abc",
        book_id=1,
        chapter_number=1,
        chapter_title="Chapter",
        book_title="Book",
    )
    rows = optimize(
        SimpleNamespace(parent=lambda pid: parent),
        {"a": dict(child=child, matches={"q": {}})},
        "",
        [],
        None,
        None,
        per_part=True,
    )
    assert rows[0]["text"] == text
    assert rows[0]["end"] == len(text)


def test_negation_in_source_even_when_quote_is_trimmed():
    text = "I didn't win by smiling at the judge!"
    assert negation_conflict("by smiling at the judge", "She won by smiling.", text)
    assert not negation_conflict(text, "She did not win by smiling.")
    assert not negation_conflict("She won by smiling.", "She won by smiling.")


def test_names_use_attested_unambiguous_pairs():
    chapters = [SimpleNamespace(text="Martha Green. " * 5)]
    assert correct("Who is Marhta Green?", chapters) == "Who is Martha Green?"
    assert correct("Who is Marhta Brown?", chapters) == "Who is Marhta Brown?"


def test_diverse_selection_keeps_semantic_and_auxiliary_hits():
    q = SimpleNamespace(query_id="a", query="What was the truth?")
    items = {
        i: dict(
            child=dict(original_text="A crowd." if i < 8 else "I confessed the truth."),
            matches={"a": dict(score=1 - i / 10, ranks={branch: 1})},
        )
        for i, branch in enumerate(["hybrid"] * 7 + ["graph", "raptor"])
    }
    assert {0, 7, 8} <= set(prioritize(list(items), items, q, "Martha Green")[:5])
