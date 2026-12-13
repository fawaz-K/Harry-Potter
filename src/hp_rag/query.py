"""One structured analysis for both transformation and routing."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import models as m


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Scope(Strict):
    book_ids: list[int] = []
    chapter_numbers: list[int] = []

    def qdrant(self):
        fields = {"book_id": self.book_ids, "chapter_number": self.chapter_numbers}
        must = [m.FieldCondition(key=k, match=m.MatchAny(any=v)) for k, v in fields.items() if v]
        return m.Filter(must=must) if must else None


class Query(Strict):
    query_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    route: Literal["global", "filtered", "no_retrieval"]
    filters: Scope = Scope()


class Analysis(Strict):
    original_query: str
    standalone_query: str
    action: Literal["direct", "rewrite", "decompose", "clarify"]
    domain: Literal["in_domain", "out_of_domain", "conversational"]
    retrieval_queries: list[Query] = Field(max_length=4)
    clarification_question: str | None = None


ANALYZE = """Classify questions about the seven Harry Potter novels. Return analysis only. Preserve wording for direct, resolve references from history for rewrite. Decompose independent comparisons into at most four queries. Preserve explicit book and chapter scope (including canonical titles) independently per query. Never infer hard filters from events. Use global if unscoped. No retrieval queries for clarification, greeting or other domains. Never answer, expand or invent facts.
Examples: 'Hello' -> conversational, direct, []. 'Who found it?' without context -> clarify. 'In book 2 chapter 5 who spoke?' -> direct, filtered, book_ids [2], chapter_numbers [5]. 'Compare books 1 and 3' -> decompose with distinct filters. With prior topic Mira, 'Where did she go?' -> rewrite 'Where did Mira go?'."""


def norm(s):
    return re.sub(r"\W+", " ", s.casefold()).strip()


def spans_series(text):
    return bool(
        re.search(
            r"\b(?:throughout|across|over|in all) (?:the |all )?(?:seven|7) (?:books|novels|volumes)\b",
            norm(text),
        )
    )


def explicit(text, chapters):
    def numbers(kind):
        return {
            int(n)
            for group in re.findall(
                r"\b" + kind + r"s?\s*#?(\d+(?:\s*(?:,|and|&|or)\s*\d+)*)", text, re.I
            )
            for n in re.findall(r"\d+", group)
        }

    books = numbers("book") | numbers("volume")
    for i, word in enumerate(("one", "two", "three", "four", "five", "six", "seven"), 1):
        if re.search(rf"\b(?:book|volume)\s+{word}\b", text, re.I):
            books.add(i)
    for i, word in enumerate(
        ("first", "second", "third", "fourth", "fifth", "sixth", "seventh"), 1
    ):
        if re.search(rf"\b{word}\s+(?:book|novel|volume)\b", text, re.I):
            books.add(i)
    nums = numbers("chapter")
    s = " " + norm(text) + " "
    for c in chapters:
        full = norm(c.book_title)
        title = full.removeprefix("harry potter and ")
        # A location or object may share the short book title. Require scope
        # language for short forms instead of treating every mention as a filter.
        if " " + full + " " in s or any(
            f" {prefix} {title} " in s
            for prefix in ("in", "from", "within", "book", "novel", "throughout")
        ):
            books.add(c.book_id)
        if any(
            f" {prefix} {norm(c.chapter_title)} " in s
            for prefix in ("chapter", "chapter called", "chapter titled", "chapter entitled")
        ):
            books.add(c.book_id)
            nums.add(c.chapter_number)
    return books, nums


def validate(a, text, chapters, history):
    if a.original_query != text:
        raise ValueError("Changed original")
    qs = a.retrieval_queries
    if a.action == "clarify" or a.domain != "in_domain":
        if qs or (a.action == "clarify" and not a.clarification_question):
            raise ValueError("Unsafe route")
        return a
    if (
        not qs
        or len({q.query_id for q in qs}) != len(qs)
        or any(q.query_id.startswith("retry-") for q in qs)
    ):
        raise ValueError("Missing or duplicate query")
    if a.action == "decompose" and len(qs) < 2:
        raise ValueError("Decomposition must have independent parts")
    if a.action == "direct" and len(qs) == 1:
        # A direct search always uses the user's exact wording. Discard model
        # paraphrases while still checking every proposed route and filter.
        a.standalone_query = text
        qs[0].query = text
    if a.action != "decompose" and (len(qs) != 1 or qs[0].query != a.standalone_query):
        raise ValueError("Unexpected transformation")
    books, nums = explicit(text, chapters)
    available = {(c.book_id, c.chapter_number) for c in chapters}
    for q in qs:
        b, n = set(q.filters.book_ids), set(q.filters.chapter_numbers)
        if q.route != ("filtered" if b or n else "global"):
            raise ValueError("Inconsistent route")
        if (books and (not b or not b <= books)) or (nums and (not n or not n <= nums)):
            raise ValueError("Lost scope")
        if not b <= {x for x, y in available} or any(
            not any(y == i and (not b or x in b) for x, y in available) for i in n
        ):
            raise ValueError("Unknown metadata")
        if not history and (
            b
            and not books
            and not re.search(
                r"\b(book|volume|novel|first|second|third|fourth|fifth|sixth|seventh)\b", text, re.I
            )
            or n
            and not nums
            and "chapter" not in text.lower()
        ):
            raise ValueError("Inferred scope")
    if not books <= {b for q in qs for b in q.filters.book_ids} or not nums <= {
        n for q in qs for n in q.filters.chapter_numbers
    }:
        raise ValueError("Incomplete scope")
    # One global top five cannot cover seven books. Partition only an explicit
    # series-wide scope, retaining the exact wording and the four-query bound.
    book_ids = sorted({b for b, _ in available})
    if (
        spans_series(text)
        and len(book_ids) == 7
        and not books
        and not nums
        and len(qs) == 1
        and not qs[0].filters.chapter_numbers
        and (not qs[0].filters.book_ids or set(qs[0].filters.book_ids) == set(book_ids))
    ):
        a.action = "decompose"
        a.retrieval_queries = [
            Query(
                query_id=f"series-{i // 2 + 1}",
                query=a.standalone_query,
                route="filtered",
                filters=Scope(book_ids=book_ids[i : i + 2]),
            )
            for i in range(0, len(book_ids), 2)
        ]
    return a


def analyze(llm, text, history, chapters):
    data = dict(question=text, history=history, books={c.book_id: c.book_title for c in chapters})
    if "chapter" in text.lower():
        data["chapters"] = {c.source_id: c.chapter_title for c in chapters}
    for attempt in range(2):
        try:
            return validate(
                llm.ask(ANALYZE, data, Analysis),
                text,
                chapters,
                history,
            )
        except ValueError:
            data["retry"] = (
                "Prior analysis failed validation. Preserve exact original, all explicit scopes and consistent routes."
            )
    return Analysis(
        original_query=text,
        standalone_query=text,
        action="clarify",
        domain="in_domain",
        retrieval_queries=[],
        clarification_question="Could you clarify the question and any book or chapter restrictions?",
    )
