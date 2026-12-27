"""Grounded answers, server-owned citations and independent support assessment."""

from pydantic import BaseModel, Field


class Answer(BaseModel):
    answer: str = Field(min_length=1)
    citations: list[str]
    insufficient_evidence: bool


def abstain():
    return Answer(
        answer="I don’t have enough verified evidence to answer.",
        citations=[],
        insufficient_evidence=True,
    )


def citations(answer, evidence):
    records = {r["id"]: r for r in evidence}
    if (
        answer.insufficient_evidence
        or not answer.citations
        or not set(answer.citations) <= records.keys()
    ):
        return []
    return [
        {
            k: records[c][k]
            for k in (
                "id",
                "book_id",
                "book_title",
                "chapter_number",
                "chapter_title",
                "source_id",
                "start",
                "end",
            )
        }
        for c in dict.fromkeys(answer.citations)
    ]
