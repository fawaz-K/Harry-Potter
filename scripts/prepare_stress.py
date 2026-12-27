"""Extend the curated set with deterministic, private attribution probes."""

import json
import re
from pathlib import Path

from hp_rag.config import Settings, digest
from hp_rag.evaluation import dataset
from hp_rag.ingest import load

SPEAKER = re.compile(
    r'[“"]([^“”"\n]{42,108}[,?!])[”"] (?:said|asked|whispered|shouted|cried|muttered|replied) ([A-Z][a-z]{2,}(?: [A-Z][a-z]{2,})?)(?=[.,])'
)


def main():
    root = Settings().root
    version, chapters = load(root / "corpus" / "manifest.json")
    source = Path("evaluation/edition.json")
    questions = dataset(source, version, chapters, "dev") + dataset(
        source, version, chapters, "test"
    )
    first_id = max(q["id"] for q in questions) + 1
    needed = 100 - len(questions)
    text = "\n".join(c.text for c in chapters)
    for book in range(1, 8):
        count = needed // 7 + int(book <= needed % 7)
        picked = 0
        for c in sorted(
            (c for c in chapters if c.book_id == book), key=lambda c: digest(c.source_id)
        ):
            if picked >= count:
                break
            for match in SPEAKER.finditer(c.text):
                quote, speaker = match.groups()
                if (
                    speaker in quote
                    or text.count(quote) != 1
                    or speaker.startswith(("Mr", "Mrs", "Professor "))
                ):
                    continue
                scope = (picked + book) % 3
                prefix = [
                    "",
                    "In book " + str(book) + ", ",
                    f"In book {book} chapter {c.chapter_number}, ",
                ][scope]
                question = prefix + ("who" if prefix else "Who") + f" said “{quote}”?"
                questions.append(
                    dict(
                        id=first_id,
                        split="test" if picked % 2 else "dev",
                        type="synthetic_attribution",
                        question=question,
                        reference=speaker,
                        spans=[dict(source_id=c.source_id, start=match.start(), end=match.end())],
                        books=[book] if scope else [],
                        chapters=[c.chapter_number] if scope == 2 else [],
                        history=[],
                        domain="in_domain",
                    )
                )
                first_id += 1
                picked += 1
                break
        if picked != count:
            raise ValueError(f"Insufficient distinct chapters in book {book}")
    out = root / "runs" / "stress-100.json"
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(
        json.dumps(dict(version=version, questions=questions), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(out, {split: len(dataset(out, version, chapters, split)) for split in ("dev", "test")})


if __name__ == "__main__":
    main()
