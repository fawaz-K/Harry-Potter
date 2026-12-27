"""Plan or run serial, offline comparisons in fresh Python processes."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

# name, profile, encoder, reranker, batch size, GPU policy
CASES = [
    ("baseline", "accuracy", "cpu", "cpu", 2, "exclusive"),
    ("reranker", "accuracy", "cpu", "cuda", 2, "exclusive"),
    ("encoder", "accuracy", "cuda", "cpu", 2, "exclusive"),
    ("half", "accuracy", "cuda", "cuda", 2, "exclusive"),
    ("batch1", "accuracy", "cuda", "cuda", 1, "exclusive"),
    ("batch4", "accuracy", "cuda", "cuda", 4, "exclusive"),
    ("shared", "accuracy", "cuda", "cuda", 2, "shared"),
    ("balanced", "balanced", "cuda", "cuda", 2, "exclusive"),
    ("fast", "fast", "cuda", "cuda", 2, "exclusive"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=[r[0] for r in CASES],
        default=["baseline", "reranker", "half", "balanced", "fast"],
    )
    parser.add_argument("--arms", nargs="+", choices=list("BCDEF"), default=["B"])
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--ids", type=int, nargs="+")
    parser.add_argument("--dataset", type=Path, default=Path("evaluation/edition.json"))
    parser.add_argument("--warm-vectors", action="store_true")
    args = parser.parse_args()
    for name, profile, embed, rank, batch, policy in CASES:
        if name not in args.cases:
            continue
        env = dict(
            os.environ,
            LLM_PROVIDER="qwen",
            OFFLINE="true",
            TASK_PROVIDERS="{}",
            INDEX_SAMPLE="0",
            HF_HUB_OFFLINE="1",
            EMBED_DEVICE=embed,
            RERANK_DEVICE=rank,
            EMBED_FP16=str(embed == "cuda"),
            RERANK_FP16=str(rank == "cuda"),
            RELEASE_MODELS="true",
            GPU_POLICY=policy,
            ALLOW_CPU_FALLBACK="false",
            RERANK_BATCH=str(batch),
            BATCH=str(batch),
            COLD_VECTORS=str(not args.warm_vectors),
            PERSISTENT_CACHE="false",
        )
        cmd = [
            sys.executable,
            "-m",
            "hp_rag.cli",
            "--offline",
            "--profile",
            profile,
            "benchmark",
            str(args.dataset),
            "--split",
            args.split,
            "--experiments",
            *args.arms,
        ]
        if args.ids:
            cmd += ["--ids", *map(str, args.ids)]
        print(name, embed, rank, batch, policy, " ".join(cmd), flush=True)
        if args.run:
            subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
