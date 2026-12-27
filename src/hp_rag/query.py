"""One structured analysis for both transformation and routing."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import models as m

from .providers import Ollama, task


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


PROFILE = re.compile(
    r"\b(?:t?ell me about|who (?:is|was)|profile of|describe)\s+([\w’'-]+(?:\s+[\w’'-]+){0,3}?)\s*(?=[,.?!;:]|\b(?:and|who|how|what|in|across|throughout)\b|$)",
    re.I,
)
IMPACT = re.compile(
    r"\b(?:affect\w*|impact\w*|influenc\w*|role|consequences?|contribut\w*)\b", re.I
)


def character_name(text):
    text = re.sub(r"\bthe (?:development|character arc) of\s+", "", text, flags=re.I)
    match = PROFILE.search(text)
    if not match:
        return ""
    name = match[1].strip()
    if re.search(
        r"\b(?:he|she|him|her|they|them|it|the|a|an|his|their|what|who|is|was|that|this|my)\b",
        name,
        re.I,
    ):
        return ""
    return name


ROLE = re.compile(
    r"\b(?:god(?:father|mother|parent|son|daughter)|guardian|best friend|close friend|"
    r"father|mother|brother|sister|cousin|uncle|aunt|wife|husband|son|daughter|"
    r"teacher|professor|headmaster|headmistress|mentor|student|member|founder|captain|leader)\b",
    re.I,
)


def role_score(name, text):
    """Favor explicit relationships near a subject mention. These are retrieval hints only."""
    words = re.findall(r"\w+", name)
    if not words or not ROLE.search(text):
        return 0
    # A surname alone is often a different family member.
    subject = re.compile(r"\b" + re.escape(words[0]) + r"\b", re.I)
    # Link the role to the subject, rather than rewarding any nearby family noun.
    role = "(?:" + ROLE.pattern + ")"
    who = r"\b" + re.escape(words[0]) + r"\b(?:\s+" + re.escape(" ".join(words[1:])) + r")?"
    if re.search(
        r"\bI(?:[’']m| am)\s+(?:his|her|your|their|[\w]+[’']s)\s+"
        + role
        + r"[\s,.”!\"’]*?(?:(?:said|cried|replied|shouted)\s+)?"
        + who,
        text,
        re.I,
    ):
        return 9
    if re.search(who + r"(?:,|\s+(?:was|is|became))\s+(?:\w+[’']?s?\s+){0,3}" + role, text, re.I):
        return 8
    if re.search(
        who + r"[^.!?]{0,55}[.!?]\s+(?:He|She|They)\s+\w+\s+(?:his|her|their)\s+" + role, text, re.I
    ):
        return 6
    best = 0
    for match in subject.finditer(text):
        nearby = text[max(0, match.start() - 180) : match.end() + 180]
        if ROLE.search(nearby):
            direct = re.search(
                r"\b(?:his|her|my|their|your|our|[\w]+[’']s)\s+(?:\w+\s+)?(?:" + ROLE.pattern + ")",
                nearby,
                re.I,
            )
            best = max(best, 1 + 2 * bool(direct) + int(name.casefold() in nearby.casefold()))
    return best


def character_plan(a, text, books, nums):
    name = character_name(text)
    if not name or not IMPACT.search(text) or spans_series(text) or len(books) > 1 or len(nums) > 1:
        return
    if (
        re.search(r"\b(?:compare|contrast|why|when|where|versus)\b", text, re.I)
        or len(a.retrieval_queries) > 2
    ):
        return
    a.action = "decompose"
    a.standalone_query = text
    # Preserve specific subjects when the impact question names them.
    impact = f"What did {name} do and how did those actions affect the story?"
    if not re.search(r"\b(?:story|plot|series|narrative)\b", text, re.I):
        impact = text
    parts = [f"Who is {name} and what are their relationships?", impact]
    if re.search(r"\b(background|upbringing|childhood|early life)\b", text, re.I):
        parts.insert(1, f"What was {name}'s background and early life?")
    a.retrieval_queries = [
        Query(
            query_id=f"profile-{i}",
            query=part,
            route="filtered" if books or nums else "global",
            filters=Scope(book_ids=sorted(books), chapter_numbers=sorted(nums)),
        )
        for i, part in enumerate(parts)
    ]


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
    character_plan(a, text, books, nums)
    qs = a.retrieval_queries
    # Each part is retrieved independently, without access to its siblings.
    subject = character_name(text)
    if subject and a.action == "decompose":
        for part in qs:
            if subject.casefold() not in part.query.casefold() and re.search(
                r"\b(?:his|her|their|he|she|they|him|them)\b", part.query, re.I
            ):
                part.query = f"{subject} — {part.query}"
    prior_books, prior_nums = set(), set()
    if (
        history
        and a.action == "rewrite"
        and not books
        and not nums
        and re.search(r"\b(?:he|she|they|him|her|his|their|it|there|that|same)\b", text, re.I)
        and not character_name(text)
    ):
        prior_books, prior_nums = explicit(history[-1].get("user", ""), chapters)
    available = {(c.book_id, c.chapter_number) for c in chapters}
    for q in qs:
        b, n = set(q.filters.book_ids), set(q.filters.chapter_numbers)
        if q.route != ("filtered" if b or n else "global"):
            raise ValueError("Inconsistent route")
        if history:
            # Past assistant answers never authorize a hard scope. Only an explicit
            # reference in the previous user turn can scope a rewritten follow-up.
            if not books and b and b != prior_books:
                q.filters.book_ids = []
                b = set()
            if not nums and n and n != prior_nums:
                q.filters.chapter_numbers = []
                n = set()
            q.route = "filtered" if b or n else "global"
            qb, qn = explicit(q.query, chapters)
            if not qb <= (books or prior_books) or not qn <= (nums or prior_nums):
                raise ValueError("Invented scope in search text")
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


class Part(Strict):
    query: str = Field(min_length=1)
    book_ids: list[int]
    chapter_numbers: list[int]


class Plan(Strict):
    domain: Literal["in_domain", "out_of_domain", "conversational"]
    action: Literal["direct", "rewrite", "decompose", "clarify"]
    parts: list[Part] = Field(max_length=4)


def local_plan(model, data):
    text = data["question"]
    plan = model.ask(
        "Classify the question. All questions about the Harry Potter novels, characters, objects, events or numbered books are in_domain. Only greetings are conversational. Unrelated subjects are out_of_domain. "
        "Return direct for a single question. For unresolved pronouns without history use clarify. For follow-ups rewrite pronouns using only history. Decompose independent comparisons into 2-4 parts. "
        "For broad character questions separate identity, relationships and consequences of actions as requested. Repeat the character's name in each part. "
        "parts is empty except for rewrite and decompose. Preserve exact scope per part with book_ids and chapter_numbers arrays. Unless explicitly scoped return empty arrays even with history. Never answer, infer scope from events, expand or add facts.",
        data,
        Plan,
    )
    parts = plan.parts
    if plan.domain != "in_domain" or plan.action == "clarify":
        parts = []
    elif plan.action == "direct":
        parts = [
            Part(query=text, **data.get("explicit_scope", dict(book_ids=[], chapter_numbers=[])))
        ]
    return Analysis(
        original_query=text,
        standalone_query=parts[0].query if plan.action == "rewrite" and parts else text,
        domain=plan.domain,
        action=plan.action,
        clarification_question="Could you clarify who or what you mean?"
        if plan.action == "clarify"
        else None,
        retrieval_queries=[
            Query(
                query_id=str(i),
                query=p.query,
                route="filtered" if p.book_ids or p.chapter_numbers else "global",
                filters=Scope(book_ids=p.book_ids, chapter_numbers=p.chapter_numbers),
            )
            for i, p in enumerate(parts, 1)
        ],
    )


def literal_plan(text, history, chapters):
    """Recover a rejected local transformation using only literal user scope."""
    books, nums = explicit(text, chapters)
    query = text
    follow = re.match(
        r"^(?:what|where|when|why|how|who)\s+(?:did|was|is|does|has|had|were|are)\s+(?:he|she|it|they)\b",
        text,
        re.I,
    )
    if follow and not (books or nums):
        if not history:
            return None
        previous = history[-1].get("user", "")
        if not previous:
            return None
        books, nums = explicit(previous, chapters)
        query = f"{previous} {text}"
    if not (
        books
        or nums
        or follow
        or character_name(text)
        or re.search(r"\b[A-Z][a-z]{2,}\b", text[1:])
    ):
        return None
    scopes = [[b] for b in sorted(books)] if 1 < len(books) <= 4 and not nums else [sorted(books)]
    action = "decompose" if len(scopes) > 1 else "rewrite" if query != text else "direct"
    plan = Analysis(
        original_query=text,
        standalone_query=query,
        domain="in_domain",
        action=action,
        retrieval_queries=[
            Query(
                query_id=str(i),
                query=query,
                route="filtered" if scope or nums else "global",
                filters=Scope(book_ids=scope, chapter_numbers=sorted(nums)),
            )
            for i, scope in enumerate(scopes, 1)
        ],
    )
    try:
        return validate(plan, text, chapters, history)
    except ValueError:
        return None


def analyze(llm, text, history, chapters):
    data = dict(question=text, history=history, books={c.book_id: c.book_title for c in chapters})
    books, nums = explicit(text, chapters)
    if books or nums:
        data["explicit_scope"] = dict(book_ids=sorted(books), chapter_numbers=sorted(nums))
    primary = task(llm, "analysis")
    local = isinstance(primary, Ollama) and not any(
        k in getattr(primary.cfg, "task_providers", {}) for k in ("rewrite", "decompose", "routing")
    )
    instruction = (
        ANALYZE
        + " Use unique short query_id values. For direct search copy the exact question. Filters are arrays of integers, empty if unscoped."
    )
    for attempt in range(2):
        try:
            a = (
                local_plan(primary, data)
                if isinstance(primary, Ollama)
                else primary.ask(instruction, data, Analysis)
            )
            overrides = getattr(getattr(llm, "cfg", None), "task_providers", {})
            if a.action in ("rewrite", "decompose") and a.action in overrides:
                a = task(llm, a.action).ask(
                    instruction + " Perform the requested " + a.action + ".", data, Analysis
                )
            if "routing" in overrides and a.retrieval_queries:
                routed = task(llm, "routing").ask(
                    instruction + " Only correct routes and scope.",
                    data | {"plan": a.model_dump()},
                    Analysis,
                )
                if [q.query for q in routed.retrieval_queries] != [
                    q.query for q in a.retrieval_queries
                ]:
                    raise ValueError("Routing changed query")
                a.retrieval_queries = routed.retrieval_queries
            if (
                local
                and a.domain == "in_domain"
                and (
                    a.action == "clarify"
                    or (
                        len(books) > 1
                        and re.search(r"\b(?:compare|contrast|openings)\b", text, re.I)
                    )
                )
            ):
                return literal_plan(text, history, chapters) or a
            return validate(a, text, chapters, history)
        except ValueError as exc:
            if "budget" in str(exc):
                raise
            if local:
                fallback = literal_plan(text, history, chapters)
                if fallback:
                    return fallback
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
