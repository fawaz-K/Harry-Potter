from test_workflow import Mock, create

from hp_rag.gemini import QuotaError
from hp_rag.generation import Answer, abstain


def test_unmatched_citations_exhaust_correction_without_displaying_draft(tmp_path):
    class UnknownCitation(Mock):
        def ask(self, instruction, data, schema, **kwargs):
            if schema is Answer:
                return Answer(answer="Draft", citations=["bogus"], insufficient_evidence=False)
            return super().ask(instruction, data, schema, **kwargs)

    result = create(tmp_path, llm=UnknownCitation(), interactive=True).run("Who?", "citations")
    assert result["hops"] == 2 and result["retry_count"] == 1
    assert not result["verified"] and not result["references"]
    assert result["answer"] == abstain().model_dump()


def test_quota_failure_is_distinct_from_missing_evidence(tmp_path):
    class Limited(Mock):
        def ask(self, *args, **kwargs):
            raise QuotaError("private details")

    result = create(tmp_path, llm=Limited()).run("Who?", "quota")
    assert result["failure_stage"] == "analyze"
    assert "quota" in result["answer"]["answer"] and "private" not in str(result["answer"])
    assert not result["answer"]["insufficient_evidence"]
