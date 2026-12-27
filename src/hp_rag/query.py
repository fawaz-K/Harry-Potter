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


def norm(s):
    return re.sub(r"\W+", " ", s.casefold()).strip()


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


ROLE = re.compile(
    r"\b(?:god(?:father|mother|parent|son|daughter)|guardian|best friend|close friend|"
    r"father|mother|brother|sister|cousin|uncle|aunt|wife|husband|son|daughter|"
    r"teacher|professor|headmaster|headmistress|mentor|student|member|founder|captain|leader)\b",
    re.I,
)
