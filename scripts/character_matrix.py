"""Preview or run serial character benchmarks after both full indexes publish."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument(
        "--answer-model", action="append", default=[], help="Additional installed Ollama tag"
    )
    parser.add_argument("--arms", nargs="+", choices=list("BCDEF"), default=list("BCDEF"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    env = dict(
        os.environ,
        OFFLINE="true",
        TASK_PROVIDERS="{}",
        INDEX_SAMPLE="0",
        HF_HUB_OFFLINE="1",
        ALLOW_CPU_FALLBACK="false",
        VERIFY_CLAIMS="true",
        EMBED_FP16="false",
        RERANK_FP16="false",
        EMBED_DEVICE="cpu",
        RERANK_DEVICE="cpu",
        BATCH="2",
        RELEASE_MODELS="true",
        GPU_POLICY="exclusive",
    )
    base = [
        sys.executable,
        "-m",
        "hp_rag.cli",
        "--offline",
        "--profile",
        "benchmark",
        "benchmark",
        "evaluation/characters.json",
        "--storage",
        "fp32",
        "--split",
        args.split,
        "--experiments",
        *args.arms,
    ]
    variants = [["--whole-answer"], []]
    variants.extend(["--answer-model", tag] for tag in dict.fromkeys(args.answer_model))
    for flags in variants:
        cmd = base + flags
        print(subprocess.list2cmdline(cmd), flush=True)
        if args.run:
            subprocess.run(cmd, cwd=root, env=env, check=True)


if __name__ == "__main__":
    main()
