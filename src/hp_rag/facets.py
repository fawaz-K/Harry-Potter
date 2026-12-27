"""Source-level hints for biographical questions. No answers or character lists."""

import re
from collections import Counter
from difflib import get_close_matches

from .query import role_score


def correct(text, chapters):
    # Only repair an adjacent name pair strongly attested in this edition.
    if not re.search(r"\b(?:who|about|describe|relationship|development|profile)\b", text, re.I):
        return text
    words = list(re.finditer(r"[A-Za-z]+", text))
    pairs = Counter()
    for chapter in chapters:
        pairs.update(re.findall(r"\b([A-Z][a-z]{2,})\s+([A-Z][a-z]{2,})\b", chapter.text))
    names = [p for p, n in pairs.items() if n >= 3]
    vocabulary = {w.lower() for pair in names for w in pair}
    edits = {}
    for i, (a, b) in enumerate(zip(words, words[1:])):
        if not text[a.end() : b.start()].isspace():
            continue
        for j, word, other in [(0, a, b), (1, b, a)]:
            token = word.group().lower()
            if len(token) < 5 or token in vocabulary:
                continue
            options = {
                p[j].lower(): p[j] for p in names if p[1 - j].lower() == other.group().lower()
            }
            near = get_close_matches(token, options, n=2, cutoff=0.82)
            if len(near) == 1:
                edits[i + j] = options[near[0]]
    for i, m in enumerate(words):
        w = m.group().lower()
        if len(w) >= 7:
            match = get_close_matches(
                w,
                [
                    "development",
                    "throughout",
                    "relationship",
                    "character",
                    "accomplishments",
                    "background",
                    "ultimately",
                ],
                n=1,
                cutoff=0.86,
            )
            if match and w != match[0]:
                edits[i] = match[0]
    for i in sorted(edits, reverse=True):
        text = text[: words[i].start()] + edits[i] + text[words[i].end() :]
    return text


def facet(topic):
    for key, pattern in [
        ("truth", r"\b(?:truth|really|actually|secret|deception|accomplishments|betray\w*)\b"),
        (
            "outcome",
            r"\b(?:ultimately|eventually|fate|outcome|afterward\w*|ended up|what became|die|died|death|killed)\b",
        ),
        ("reputation", r"\b(?:famous|fame|reputation|celebrity|renown\w*)\b"),
        ("impact", r"\b(?:impact|affect\w*|influenc\w*|consequence\w*|important|develop\w*)\b"),
        ("identity", r"\b(?:who is|who was|relationship|related|guardian)\b"),
    ]:
        if re.search(pattern, topic, re.I):
            return key
    return "general"


CUES = {
    "truth": (
        r"\b(?:i had to|i did|i was|i took|i used|i made)\b.{1,220}\bi (?:had|was|did|took|made|used)\b",
        r"\b(?:actually|really|truth|confess\w*|admit\w*|pretend\w*|lied|betray\w*)\b",
        r"\b(?:i had to|i never|i didn.t|secret|steal|stolen|fraud|credit|instead|claim\w*|other way around)\b",
        r"\b(?:forget|forgot|remember|deny|denied|proof|lied|trick\w*|evidence|believed)\b",
    ),
    "outcome": (
        r"\b(?:backfir\w*|as a result|ended up|ever since|no longer|left (?:him|her|them)|never recovered)\b",
        r"\b(?:backfir\w*|explod\w*|unconscious|dead|died|death|disappeared|injur\w*|fell|struck|curse\w*)\b",
        r"\b(?:hospital|ward|patient\w*|recover\w*|healer\w*|permanent|lost|memory|remember)\b",
    ),
    "reputation": (
        r"\b(?:famous|fans|autograph\w*|celebrity|award\w*|popular|best.sell\w*)\b",
        r"\b(?:book\w*|photograph\w*|crowd|writer|author|publish\w*|signing)\b",
    ),
    "impact": (
        r"\b(?:because|thanks to|if it hadn.t|help\w*|protect\w*|save\w*|instead|changed|decided)\b",
    ),
}


def relevance(topic, text, name):
    kind = facet(topic)
    if kind == "identity":
        return role_score(name, text)
    if kind == "outcome" and name:
        subject = re.escape(name.split()[0])
        action = r"(?:fell|falling|struck|hit|killed|murdered)"
        if re.search(rf"\b{subject}\b.{{0,120}}\b{action}\b|\b{action}\b.{{0,120}}\b{subject}\b", text, re.I | re.S):
            return 20
        event = r"(?:fell|falling|struck|curse\w*|hit|killed|murdered|died)"
        if re.search(rf"\b{subject}\b.{{0,220}}\b{event}\b|\b{event}\b.{{0,220}}\b{subject}\b", text, re.I | re.S):
            return 5 + sum(bool(re.search(pattern, text, re.I)) for pattern in CUES[kind])
    return sum(bool(re.search(pattern, text, re.I)) for pattern in CUES.get(kind, ()))


def prioritize(ids, items, q, focus):
    # Reserve semantic and auxiliary evidence without requiring name repetition
    # in first-person dialogue. Never import a candidate from another scope.
    if not ids:
        return []

    def score(cid):
        item = items[cid]
        match = item["matches"][q.query_id]
        return (relevance(q.query, item["child"]["original_text"], focus), match["score"])

    ranked = sorted(ids, key=score, reverse=True)
    keep = [
        ranked[0],
        max(ids, key=lambda cid: items[cid]["matches"][q.query_id]["score"]),
        *ranked[1:2],
    ]
    for branch in ("raptor", "graph"):
        best = next(
            (cid for cid in ranked if branch in items[cid]["matches"][q.query_id].get("ranks", {})),
            None,
        )
        if best is not None:
            keep.append(best)
    return list(dict.fromkeys(keep + ids))


def negation_conflict(quote, statement, text=""):
    def negative(s):
        return re.search(r"\b(?:not|no|never|neither|without|nothing|cannot)\b|n['’]t\b", s, re.I)

    if text and quote in text:
        prefix = re.split(r"[.!?,;:\n]", text.partition(quote)[0])[-1]
        quote = prefix[-60:] + quote
    if not negative(quote) or negative(statement):
        return False

    # Require an overlapping predicate or method. Quoting a negative clause
    # cannot by itself prove the same affirmative action.
    def terms(s):
        return set(re.findall(r"\b[a-z]{4,}\b", s.casefold())) - {
            "said",
            "that",
            "this",
            "with",
            "from",
            "have",
            "they",
            "their",
            "would",
            "there",
            "were",
            "what",
            "never",
            "could",
        }

    return bool(terms(quote) & terms(statement))
