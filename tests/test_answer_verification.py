import pytest
from test_workflow import Mock, create

from hp_rag.context import answer_limit
from hp_rag.gemini import QuotaError
from hp_rag.generation import REVISE, Answer, Verdict, Verification, abstain, citations, generate
from hp_rag.query import Analysis, Query, Scope, validate


class ChapterCitations(Mock):
    def ask(self, instruction, data, schema, **kwargs):
        if schema == Answer:
            return Answer(
                answer="Mira.",
                citations=[data["evidence"][0]["source_id"]],
                insufficient_evidence=False,
            )
        return super().ask(instruction, data, schema, **kwargs)


def test_chapter_citation_needs_unique_passage_and_verification(tmp_path):
    app = create(tmp_path, llm=ChapterCitations())
    result = app.run("Who carried the key?", "chapter")
    assert result["verified"]
    assert result["answer"]["citations"] == [result["context"][0]["id"]]
    evidence = result["context"] + [dict(result["context"][0], id="Eother")]
    answer = generate(app.llm, "Who?", [], evidence)
    assert not citations(answer, evidence)


class Verifier(ChapterCitations):
    def __init__(self, *outputs):
        self.outputs = iter(outputs)
        self.attempts = 0

    def ask(self, instruction, data, schema, **kwargs):
        if schema is Verification:
            self.attempts += 1
            assert kwargs["flash"]
            assert data["answer"]["citations"] == [row["id"] for row in data["evidence"]]
            return schema.model_validate_json(next(self.outputs))
        return super().ask(instruction, data, schema, **kwargs)


def test_malformed_verification_retries_without_retrieving_again(tmp_path):
    llm = Verifier('{"supported":', '{"supported":true}')
    result = create(tmp_path, llm=llm).run("Who?", "retry")
    assert llm.attempts == 2 and result["hops"] == 1
    assert result["verified"] and result["references"]


def test_repeated_invalid_verification_is_an_error_and_does_not_leak_draft(tmp_path):
    llm = Verifier("", '{"supported":"yes"}', '{"supported":true}')
    app = create(tmp_path, llm=llm)
    result = app.run("Who?", "format")
    assert llm.attempts == 2 and result["failure"] == "ValidationError"
    assert result["failure_stage"] == "verify"
    assert not result["verified"] and not result["references"] and not result["history"]
    assert not result["answer"]["insufficient_evidence"]
    assert "format" in result["answer"]["answer"] and "Mira" not in result["answer"]["answer"]
    again = app.run("Who?", "format")
    assert again["verified"] and not again["failure_stage"] and len(again["history"]) == 1


def test_negative_verdict_still_abstains(tmp_path):
    llm = Verifier('{"supported":false}')
    result = create(tmp_path, llm=llm, retries=0).run("Who?", "unsupported")
    assert llm.attempts == 1 and not result["verified"] and not result["failure"]
    assert not result["references"] and result["answer"] == abstain().model_dump()


def test_duplicate_guarded_search_rechecks_evidence_before_verification(tmp_path):
    class Dialogue(Mock):
        def ask(self, instruction, data, schema, **kwargs):
            if schema is Verdict:
                if "Re-read" in instruction:
                    return Verdict(supported=True)
                return Verdict(supported=False, follow_up="Who helped Alex?")
            return super().ask(instruction, data, schema, **kwargs)

    result = create(tmp_path, llm=Dialogue()).run("Who carried the key?", "dialogue")
    assert result["hops"] == 2 and result["retry_count"] == 1
    assert result["verified"] and result["trace"][-3:] == ["generate", "verify", "finish"]


def test_rejected_draft_after_recheck_gets_one_independently_verified_revision(tmp_path):
    class Dialogue(Mock):
        drafts = []
        checked = []

        def ask(self, instruction, data, schema, **kwargs):
            if schema is Verdict:
                return Verdict(supported="Re-read" in instruction, follow_up="Who helped Alex?")
            if schema is Answer:
                self.drafts.append(instruction)
                return Answer(
                    answer="Mira." if instruction == REVISE else "Mira Smith, the keeper.",
                    citations=[data["evidence"][0]["id"]],
                    insufficient_evidence=False,
                )
            if schema is Verification:
                self.checked.append(data["answer"]["answer"])
                return Verification(supported=self.checked[-1] == "Mira.")
            return super().ask(instruction, data, schema, **kwargs)

    llm = Dialogue()
    state = create(tmp_path, llm=llm).run("Who carried the key?", "revision")
    assert state["hops"] == 2 and state["retry_count"] == 2
    assert state["trace"][-5:] == ["generate", "verify", "generate", "verify", "finish"]
    assert len(set(llm.drafts)) == 2 and llm.checked == ["Mira Smith, the keeper.", "Mira."]
    assert state["verified"] and state["references"]
    assert state["history"][-1]["assistant"] == "Mira."


def test_rejected_revision_abstains_and_cannot_leak_into_next_turn(tmp_path):
    llm = Verifier('{"supported":false}', '{"supported":false}', '{"supported":true}')
    app = create(tmp_path, llm=llm, retries=1)
    first = app.run("Who carried the key?", "revision")
    assert first["retry_count"] == 1 and first["hops"] == 1 and llm.attempts == 2
    assert not first["references"] and first["answer"] == abstain().model_dump()
    again = app.run("Who carried the key?", "revision")
    assert again["verified"] and not again["revision_ids"]


def test_unmatched_citations_exhaust_correction_without_displaying_draft(tmp_path):
    class UnknownCitation(Mock):
        def ask(self, instruction, data, schema, **kwargs):
            if schema is Answer:
                return Answer(answer="Draft", citations=["bogus"], insufficient_evidence=False)
            assert schema is not Verification
            return super().ask(instruction, data, schema, **kwargs)

    result = create(tmp_path, llm=UnknownCitation(), interactive=True).run("Who?", "citations")
    assert result["hops"] == 3 and result["failure"] == "CitationError"
    assert not result["verified"] and not result["references"]
    assert "citations" in result["answer"]["answer"] and "Draft" not in result["answer"]["answer"]


def test_quota_failure_is_distinct_from_missing_evidence(tmp_path):
    class Limited(Mock):
        def ask(self, *args, **kwargs):
            raise QuotaError("private details")

    result = create(tmp_path, llm=Limited()).run("Who?", "quota")
    assert result["failure_stage"] == "analyze"
    assert "quota" in result["answer"]["answer"] and "private" not in str(result["answer"])
    assert not result["answer"]["insufficient_evidence"]


def test_direct_search_discards_paraphrase_but_preserves_scope_checks():
    text = "How did Neville develop throughout the seven books?"
    analysis = Analysis(
        original_query=text,
        standalone_query="How did Neville Longbottom develop?",
        action="direct",
        domain="in_domain",
        retrieval_queries=[Query(query_id="1", query="Neville development", route="global")],
    )
    checked = validate(analysis, text, [], [])
    assert checked.standalone_query == checked.retrieval_queries[0].query == text
    checked.retrieval_queries[0].filters = Scope(book_ids=[2])
    with pytest.raises(ValueError, match="Inconsistent route"):
        validate(checked, text, [], [])


def test_series_generation_reserves_the_same_larger_budget_as_context(tmp_path):
    class Capture(Mock):
        def ask(self, instruction, data, schema, **kwargs):
            if schema is Answer:
                self.limit = kwargs["limit"]
            return super().ask(instruction, data, schema, **kwargs)

    llm = Capture()
    app = create(tmp_path, llm=llm, output_tokens=1024, series_output_tokens=4096,
                 local_context=8192)
    text = "How did Mira develop throughout the seven books?"
    assert app.run(text, "series")["verified"]
    assert llm.limit == answer_limit(app.cfg, text) == 4096
    assert app.run("Who carried the key?", "ordinary")["verified"]
    assert llm.limit == 1024
