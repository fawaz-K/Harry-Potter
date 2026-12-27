"""Offline model screen with identical development passages, no retrieval."""

import json
import time
from pathlib import Path

from hp_rag.config import Settings
from hp_rag.generation import generate, verify_answer
from hp_rag.ingest import load
from hp_rag.providers import Providers


def main():
    cfg = Settings(offline=True, llm_provider="ollama", task_providers={})
    version, chapters = load(cfg.root / "corpus/manifest.json")
    by_source = {c.source_id: c for c in chapters}
    questions = []
    for name in ("edition", "characters"):
        dataset = json.loads(Path(f"evaluation/{name}.json").read_text(encoding="utf8"))
        assert version == dataset["version"]
        questions.extend(
            q
            for q in dataset["questions"]
            if q["split"] == "dev" and q["id"] in (2, 9, 18, 102, 103, 104)
        )
    for tag in ("qwen3.5:4b-q4_K_M", "qwen3-vl:4b-instruct-q4_K_M", "llama3.2:latest"):
        llm = Providers(cfg.model_copy(update=dict(ollama_model=tag)))
        try:
            for q in questions:
                evidence = []
                for i, span in enumerate(q["spans"], 1):
                    c = by_source[span["source_id"]]
                    evidence.append(
                        dict(
                            id=f"E{i}",
                            book_id=c.book_id,
                            chapter_number=c.chapter_number,
                            source_id=c.source_id,
                            text=c.text[max(0, span["start"] - 300) : span["end"] + 300],
                        )
                    )
                start = time.monotonic()
                try:
                    a = generate(llm, q["question"], [], evidence, limit=300)
                    cited = [r for r in evidence if r["id"] in a.citations]
                    passed = bool(
                        cited
                        and not a.insufficient_evidence
                        and verify_answer(llm, q["question"], cited, a)
                    )
                    print(
                        tag,
                        q["id"],
                        passed,
                        round(time.monotonic() - start, 1),
                        a.answer[:280],
                        flush=True,
                    )
                except Exception as exc:
                    print(tag, q["id"], type(exc).__name__, flush=True)
        finally:
            llm.unload()
            llm.close()


if __name__ == "__main__":
    main()
