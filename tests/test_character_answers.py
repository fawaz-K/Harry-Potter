from types import SimpleNamespace

import pytest
from sample_books import fixture
from test_workflow import Mock, create

from hp_rag.claims import Draft, check, propose
from hp_rag.generation import Verification
from hp_rag.ingest import load
from hp_rag.query import Analysis, Query, Scope, character_name, role_score, validate
from hp_rag.retrieval import rerank


def plan(text, queries, action="decompose"):
    return Analysis(
        original_query=text,
        standalone_query=queries[0].query if action == "rewrite" else text,
        domain="in_domain",
        action=action,
        retrieval_queries=queries,
    )


def scoped(i, query, books):
    return Query(query_id=str(i), query=query, route="filtered", filters=Scope(book_ids=books))


@pytest.mark.parametrize("prefix", ["tell", "ell"])
def test_sirius_replay(tmp_path, prefix):
    _, chapters = load(fixture(tmp_path))
    text = prefix + " me about sirius black who is he how did affect the story etc"
    a = plan(
        text,
        [
            scoped(1, "Who is Sirius Black?", [7]),
            scoped(2, "How did Sirius Black affect the story?", [3, 4, 5, 6, 7]),
        ],
    )
    checked = validate(a, text, chapters, [dict(user="Who is Sirius Black?", assistant="Book 7")])
    assert character_name(text) == "sirius black"
    assert all(
        q.route == "global" and q.filters == Scope() and "sirius black" in q.query.lower()
        for q in checked.retrieval_queries
    )
    assert checked.retrieval_queries[0].query != checked.retrieval_queries[1].query


def test_independent_profile_parts_keep_the_named_subject(tmp_path):
    _, chapters = load(fixture(tmp_path))
    text = "Tell me about Mira. Who is she and how did her actions affect the story throughout the series?"
    analysis = plan(
        text,
        [
            Query(query_id=str(i), query=q, route="global")
            for i, q in enumerate(
                ["Who is Mira?", "What is her background?", "How did her actions affect the story?"]
            )
        ],
    )
    checked = validate(analysis, text, chapters, [])
    assert all("Mira" in q.query for q in checked.retrieval_queries)


def test_scope_cannot_come_from_an_assistant(tmp_path):
    _, chapters = load(fixture(tmp_path))
    text = "Where did he go?"
    for user, expected in [("Who is Mira?", []), ("In book 2 who is Mira?", [2])]:
        a = plan(text, [scoped(1, "Where did Mira go?", [2])], "rewrite")
        checked = validate(a, text, chapters, [dict(user=user, assistant="Book 2")])
        assert checked.retrieval_queries[0].filters.book_ids == expected
    a = plan(text, [scoped(1, "Where did Mira go in book 2?", [2])], "rewrite")
    with pytest.raises(ValueError, match="Invented"):
        validate(a, text, chapters, [dict(user="Who is Mira?")])


class Reviewer(Mock):
    def ask(self, instruction, data, schema, **kw):
        if schema == Draft:
            e = data["evidence"][0]
            return Draft(
                claims=[
                    dict(
                        part=i + 1,
                        statement=s,
                        passage=e["id"],
                        quote="Mira carried",
                        status="fact",
                    )
                    for i, s in enumerate(["Mira carried a key.", "Mira killed the keeper."])
                ]
            )
        if schema == Verification:
            assert "rumor" in instruction
            return Verification(supported=data["claim"]["statement"] == "Mira carried a key.")
        return super().ask(instruction, data, schema, **kw)


def test_partial_answer_is_verified_and_does_not_leak_rejected_claim(tmp_path):
    app = create(tmp_path, llm=Reviewer(), llm_provider="qwen", task_providers={})
    result = app.ask(
        "Tell me about Mira. Who is she and how did she affect the story?", include_evidence=True
    )
    assert result["verified"] and result["partial"] and result["sources"]
    assert result["performance"]["claim_checks"] == 2
    assert "Mira carried" in result["answer"] and "couldn’t verify" in result["answer"]
    assert "killed" not in result["answer"]


def test_claim_provenance_before_model():
    row = dict(id="E1", text="Mira carried a key.", book_id=1, chapter_number=1)
    question = "Who is Mira?"
    a = plan(question, [scoped(1, question, [1])], "direct").model_dump()
    claim = dict(
        part=1, statement="Mira carried a key.", passage="E1", quote="Mira carried", status="fact"
    )
    for bad in (
        dict(quote="Mira invented"),
        dict(passage="E2"),
        dict(part=2),
        dict(status="uncertain"),
    ):
        answer, _ = check(None, None, a, [row], [claim | bad])
        assert answer.insufficient_evidence and not answer.citations
    a["retrieval_queries"][0]["filters"]["book_ids"] = [2]
    assert check(None, None, a, [row], [claim])[0].insufficient_evidence


def test_multibook_selection_retains_strong_hits():
    candidates = {
        str(i): dict(
            child=dict(book_id=book, original_text=str(i)), matches={"a": dict(rank=i + 1)}
        )
        for i, book in enumerate([1, 1, 1, 1, 1, 2, 3])
    }
    q = Query(query_id="a", query="Who is Mira?", route="global")
    ranker = SimpleNamespace(scores=lambda pairs: [0.98, 0.96, 0.92, 0.89, 0.88, 0.8, 0.02])
    selected = rerank(candidates, [q], ranker, diverse=True)
    assert list(selected)[:2] == ["0", "1"] and "5" in selected and "6" not in selected


def test_identity_reserves_low_scoring_relationship_only_for_named_subject():
    texts = [
        "Mira headed the newspaper story.",
        "A sketch of Mira appeared on the cover.",
        "Mira entered the shop.",
        "Tomas was her guardian.",
        "Mira was his guardian.",
    ]
    candidates = {
        str(i): dict(child=dict(book_id=1, original_text=text), matches={"a": dict(rank=i + 1)})
        for i, text in enumerate(texts)
    }
    q = Query(query_id="a", query="Who is Mira?", route="global")
    ranker = SimpleNamespace(scores=lambda pairs: [0.99, 0.96, 0.9, 0.3, 0.02])
    selected = rerank(candidates, [q], ranker, k=3, diverse=True, focus="Mira")
    assert list(selected) == ["4", "0", "1"]
    assert "4" not in rerank(candidates, [q], ranker, k=3)


def test_quoted_fragment_still_requires_exact_source_text():
    row = dict(id="E1", text="Mira carried a key.", book_id=1, chapter_number=1)
    question = "Who is Mira?"
    a = plan(question, [scoped(1, question, [1])], "direct").model_dump()
    claim = dict(part=1, statement=row["text"], passage="E1", quote='"Mira carried"', status="fact")
    reviewer = Reviewer()
    cfg = SimpleNamespace(output_tokens=128, context_window=4096)
    assert check(reviewer, cfg, a, [row], [claim])[0].citations == ["E1"]
    assert not check(None, None, a, [row], [claim | dict(quote='"Mira stole"')])[0].citations


def test_direct_introduction_beats_unrelated_family_and_maps_back_to_source():
    question = "Who is Mira Green?"
    analysis = plan(question, [scoped(1, question, [1])], "direct").model_dump()
    distractor = "My brother had a nightmare. Mira Green walked in."
    intro = "“I’m his guardian,” said Mira."
    assert role_score("Mira Green", intro) > role_score("Mira Green", distractor)
    evidence = [
        dict(id=key, text=text, book_id=1, chapter_number=1)
        for key, text in [("Eabc", distractor), ("Edef", intro)]
    ]

    class Writer(Reviewer):
        def ask(self, instruction, data, schema, **kwargs):
            assert [item["text"] for item in data["evidence"]] == [intro]
            return Draft(
                claims=[
                    dict(
                        part=1,
                        statement="Mira is his guardian.",
                        passage=label,
                        quote="his guardian",
                        status="fact",
                    )
                    for label in ("E1", "E2")
                ]
            )

    cfg = SimpleNamespace(output_tokens=512, context_window=4096)
    claims = propose(Writer(), cfg, analysis, evidence)
    assert [claim["passage"] for claim in claims] == ["Edef"]


def test_relationship_cannot_be_borrowed_from_another_citation():
    question = "Who is Mira?"
    analysis = plan(question, [scoped(1, question, [1])], "direct").model_dump()
    evidence = [
        dict(id="E1", text="Mira was a friend.", book_id=1, chapter_number=1),
        dict(id="E2", text="Mira was his guardian.", book_id=1, chapter_number=1),
    ]
    claim = dict(
        part=1,
        statement="Mira was his guardian.",
        quote="Mira was a friend",
        passage="E1",
        status="fact",
    )
    assert check(None, None, analysis, evidence, [claim])[0].insufficient_evidence


def test_profile_parts_keep_their_own_evidence_and_part_numbers():
    text = "Tell me about Mira. Who is she and how did she affect the story?"
    analysis = plan(
        text, [scoped(1, "Who is Mira?", [1]), scoped(2, "What did Mira do?", [1])]
    ).model_dump()
    evidence = [
        dict(
            id="Eintro",
            text="Mira was his guardian.",
            book_id=1,
            chapter_number=1,
            matches={"1": True},
        ),
        dict(
            id="Eact", text="Mira carried a key.", book_id=1, chapter_number=1, matches={"2": True}
        ),
    ]

    class Writer(Reviewer):
        def ask(self, instruction, data, schema, **kw):
            assert len(data["evidence"]) == 1
            row = data["evidence"][0]
            return Draft(
                claims=[
                    dict(
                        part=1,
                        statement=row["text"],
                        passage=row["id"],
                        quote=row["text"],
                        status="fact",
                    )
                ]
            )

    cfg = SimpleNamespace(output_tokens=512, context_window=4096)
    claims = propose(Writer(), cfg, analysis, evidence)
    assert [(c["part"], c["passage"]) for c in claims] == [(1, "Eintro"), (2, "Eact")]


def test_one_scene_cannot_cover_series_impact():
    question = "How did Mira affect the story throughout the series?"
    analysis = plan(question, [scoped(1, question, [1])], "direct").model_dump()
    evidence = [dict(id="E1", text="Mira carried a key.", book_id=1, chapter_number=1)]
    claim = dict(
        part=1, statement="Mira carried a key.", quote="Mira carried", passage="E1", status="fact"
    )
    answer, missing = check(
        Reviewer(),
        SimpleNamespace(context_window=4096, output_tokens=512),
        analysis,
        evidence,
        [claim],
    )
    assert answer.citations == ["E1"] and missing == [question]
