"""Retrieve locally without inference from Ollama. No uploads or web services."""

import argparse
import json
import os
from pathlib import Path
from uuid import uuid4

from hp_rag.colab import prepare
from hp_rag.config import Settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument(
        "--part", action="append", help="Optional focused search. Repeat for multi-part questions."
    )
    parser.add_argument("--book", type=int, choices=range(1, 8))
    parser.add_argument(
        "--both", action="store_true", help="Also use the published RAPTOR and GraphRAG indexes."
    )
    args = parser.parse_args()
    texts = args.part or [args.question]
    if not args.question.strip() or len(texts) > 4 or any(not t.strip() for t in texts):
        parser.error("Use one question and at most four non-empty parts.")
    os.environ["HF_HUB_OFFLINE"] = "1"
    cfg = Settings(
        root=Path("data"),
        offline=True,
        llm_provider="qwen",
        task_providers={},
        qwen_model="qwen3.5:4b-q4_K_M",
        ollama_url="http://127.0.0.1:11434",
        qdrant_url="http://127.0.0.1:6333",
        vector_storage="fp32",
        embed_device="cuda",
        rerank_device="cuda",
        embed_fp16=True,
        rerank_fp16=True,
        batch=2,
        rerank_batch=2,
        gpu_policy="exclusive",
        release_models=True,
        allow_cpu_fallback=False,
        raptor_enabled=args.both,
        graph_enabled=args.both,
        strategy="enabled",
        index_sample=0,
    )
    evidence = prepare(cfg, args.question, parts=texts, book=args.book, infer_scope=False)
    folder = cfg.root / "colab"
    folder.mkdir(exist_ok=True)
    path = folder / f"evidence-{uuid4().hex[:8]}.json"
    path.write_text(
        json.dumps(dict(question=args.question, evidence=evidence), ensure_ascii=False, indent=2),
        encoding="utf8",
    )
    print(f"{len(evidence)} passages. Review before uploading to Colab: {path.resolve()}")


if __name__ == "__main__":
    main()
