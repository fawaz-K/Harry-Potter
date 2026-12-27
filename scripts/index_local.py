"""Low-memory full build, optional paired benchmark after integrity checks."""

import os
import sys

os.environ.update(
    OFFLINE="true",
    LLM_PROVIDER="qwen",
    TASK_PROVIDERS="{}",
    INDEX_SAMPLE="0",
    DEVICE="cpu",
    EMBED_DEVICE="cpu",
    RERANK_DEVICE="cpu",
    RELEASE_MODELS="true",
    HF_HUB_OFFLINE="1",
    OMP_NUM_THREADS="4",
    TOKENIZERS_PARALLELISM="false",
    OPENBLAS_NUM_THREADS="1",
    BATCH="4",
)

from hp_rag.cli import main

if __name__ == "__main__":
    evaluate = "--benchmark" in sys.argv
    sys.argv = ["hp-rag", "index", "both"]
    main()
    if evaluate:
        for split in ("dev", "test"):
            sys.argv = ["hp-rag", "benchmark", "evaluation/edition.json", "--split", split]
            main()
