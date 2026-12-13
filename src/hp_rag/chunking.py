"""Semantic parent-child segmentation. All spans are half-open character ranges."""

import re
from uuid import NAMESPACE_URL, uuid5

from .config import digest

SENTENCE = r"""[.!?][”"’']*(?:\s+|$)|\n\n+"""


def offsets(tokenizer, text):
    return tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)[
        "offset_mapping"
    ]


def breaks(text, model):
    ends = sorted({m.end() for m in re.finditer(SENTENCE, text)} | {len(text)})
    spans = [(a, b) for a, b in zip([0] + ends, ends) if text[a:b].strip()]
    # Long unpunctuated spans are split by the hard cap in windows().
    units = [text[a:b] for a, b in spans]
    vectors = model.sentence_vectors(units)
    return {b: float(u @ v) for (_, b), u, v in zip(spans, vectors, vectors[1:])}


def windows(text, tokenizer, cap, overlap, semantic, threshold=0.55, fraction=0.6):
    if not 0 <= overlap < cap:
        raise ValueError("Overlap must be smaller than target")
    tokens = offsets(tokenizer, text)
    if not tokens:
        return
    left = 0
    while left < len(text):
        local = tokens if not left else offsets(tokenizer, text[left : left + cap * 12])
        if not local:
            yield left, len(text)
            return
        right = left + local[min(len(local), cap) - 1][1]
        if right <= left:
            raise ValueError("Invalid tokenizer offsets")
        if not text[right:].strip():
            right = len(text)
        else:
            low = left + local[max(0, int(min(len(local), cap) * fraction) - 1)][1]
            candidates = [
                (score, -end)
                for end, score in semantic.items()
                if low <= end <= right and score < threshold
            ]
            if candidates:
                right = -min(candidates)[1]
        while len(part := offsets(tokenizer, text[left:right])) > cap:
            right = min(right - 1, left + part[cap - 1][1])
        if right <= left:
            raise ValueError("Token cap cannot fit a character")
        yield left, right
        if right == len(text):
            break
        next_left = left + part[-overlap][0] if 0 < overlap < len(part) else right
        left = next_left if next_left > left else right


def hierarchy(chapter, version, model, cfg):
    sem = breaks(chapter.text, model)

    def split(a, b, size, overlap):
        local = {k - a: v for k, v in sem.items() if a < k < b}
        for x, y in windows(
            chapter.text[a:b],
            model.tokenizer,
            size,
            overlap,
            local,
            cfg.similarity,
            cfg.min_fraction,
        ):
            yield a + x, a + y

    spans = (
        (a, b, list(split(a, b, cfg.child, cfg.child_overlap)))
        for a, b in split(0, len(chapter.text), cfg.parent, cfg.parent_overlap)
    )
    meta = chapter.model_dump(exclude={"text"}) | dict(corpus_version=version)

    def record(a, b):
        return meta | dict(start=a, end=b, original_text=chapter.text[a:b])

    for a, b, child_spans in spans:
        pid = parent_uuid(version, chapter.source_id, a, b)
        parent = record(a, b) | dict(parent_id=pid)
        children = []
        for n, (x, y) in enumerate(child_spans):
            child = record(x, y) | dict(
                child_id=child_uuid(pid, x, y),
                parent_id=pid,
                chunk_index=n,
            )
            children.append(child)
        yield parent, children


def parent_uuid(version, source, start, end):
    """Preserve the UUID namespace used by the published seven-book semantic index."""
    return str(uuid5(NAMESPACE_URL, digest([version, "B", source, start, end])))


def child_uuid(pid, start, end):
    return str(uuid5(NAMESPACE_URL, f"{pid}:{start}:{end}"))
