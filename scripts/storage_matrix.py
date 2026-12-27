"""Run paired offline storage and shortlist tests. No migrations or alias switches."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from performance_gate import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=["fp32", "colbert16", "fp16"],
        default=["fp32", "colbert16", "fp16"],
    )
    parser.add_argument(
        "--pools", nargs="+", type=int, choices=(0, 100, 200), default=[0, 100, 200]
    )
    parser.add_argument("--arms", nargs="+", choices=list("BCDEF"), default=["B"])
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--dataset", type=Path, default=Path("evaluation/edition.json"))
    args = parser.parse_args()
    env = dict(
        os.environ,
        OFFLINE="true",
        TASK_PROVIDERS="{}",
        INDEX_SAMPLE="0",
        HF_HUB_OFFLINE="1",
        ALLOW_CPU_FALLBACK="false",
        EMBED_FP16="false",
        RERANK_FP16="false",
        EMBED_DEVICE="cpu",
        RERANK_DEVICE="cpu",
        RELEASE_MODELS="true",
        GPU_POLICY="exclusive",
    )
    cases = dict.fromkeys([("fp32", 0)] + [(v, p) for v in args.variants for p in args.pools])
    baseline = None
    failed = False
    for variant, pool in cases:
        cmd = [
            sys.executable,
            "-m",
            "hp_rag.cli",
            "--offline",
            "--profile",
            "benchmark",
            "benchmark",
            str(args.dataset),
            "--split",
            args.split,
            "--experiments",
            *args.arms,
            "--storage",
            variant,
            "--colbert-pool",
            str(pool),
        ]
        print(subprocess.list2cmdline(cmd), flush=True)
        if not args.run:
            continue
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, env=env) as process:
            first = process.stdout.readline().strip()
            print(first, flush=True)
            for line in process.stdout:
                print(line, end="", flush=True)
            if process.wait() or not first:
                raise SystemExit("Experiment failed. Check the collection and server logs.")
        folder = Path(first)
        if baseline is None:
            baseline = folder
            continue
        result = compare(baseline, folder, storage=True)
        report = json.dumps(result, indent=2)
        (folder / "storage-comparison.json").write_text(report, encoding="utf-8")
        print(report, flush=True)
        failed |= any(r["regressions"] for r in result.values())
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
