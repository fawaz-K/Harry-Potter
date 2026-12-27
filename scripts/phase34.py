"""Paired offline B-F runs. Keep samples and manifests private in data/runs."""

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]


def monitor(stop, folder):
    with (folder / "samples.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time", "gpu_pct", "vram_mib", "ram_mib", "ram_pct"])
        while not stop.is_set():
            start = time.monotonic()
            try:
                gpu, vram = map(
                    int,
                    subprocess.check_output(
                        [
                            "nvidia-smi",
                            "-i",
                            "0",
                            "--query-gpu=utilization.gpu,memory.used",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                        timeout=8,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    .strip()
                    .split(","),
                )
                memory = psutil.virtual_memory()
                writer.writerow(
                    [
                        time.time(),
                        gpu,
                        vram,
                        round((memory.total - memory.available) / 2**20),
                        memory.percent,
                    ]
                )
                stream.flush()
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                print("Sampler", type(exc).__name__, flush=True)
            stop.wait(max(0.1, 1 - (time.monotonic() - start)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", choices=["phase34", "phase35", "phase36"], default="phase35")
    parser.add_argument("--only", nargs="+", help="Restrict to selected dataset-split-arm blocks")
    args = parser.parse_args()
    os.chdir(ROOT)
    folder = Path("data/runs") / time.strftime(args.label + "-%Y%m%d-%H%M%S")
    folder.mkdir()
    print(folder, flush=True)
    env = dict(
        os.environ,
        OFFLINE="true",
        LLM_PROVIDER="qwen",
        QWEN_MODEL="qwen3.5:4b-q4_K_M",
        OLLAMA_MODEL="qwen3.5:4b-q4_K_M",
        TASK_PROVIDERS="{}",
        HF_HUB_OFFLINE="1",
        INDEX_SAMPLE="0",
        EMBED_DEVICE="cuda",
        RERANK_DEVICE="cuda",
        EMBED_FP16="true",
        RERANK_FP16="true",
        ALLOW_CPU_FALLBACK="false",
        GPU_POLICY="exclusive",
        RELEASE_MODELS="true",
        WARM_WORKER="false",
        BATCH="2",
        RERANK_BATCH="2",
        PERSISTENT_CACHE="false",
        VERIFY_CLAIMS="true",
        QDRANT_URL="http://127.0.0.1:6333",
        PYTHONUTF8="1",
        ROOT="data",
    )
    # Keep the original splits and avoid counting the identity question twice.
    blocks = [
        ("sirius", "dev", []),
        ("characters", "dev", [101, 103, 104]),
        ("characters", "test", []),
        ("edition", "dev", []),
        ("edition", "test", []),
    ]
    if args.label == "phase36":
        blocks.insert(0, ("lockhart", "dev", []))
    stop = threading.Event()
    thread = threading.Thread(target=monitor, args=(stop, folder), daemon=True)
    thread.start()
    failures = []
    try:
        for name, split, ids in blocks:
            for arm in "BCDEF":
                label = f"{name}-{split}-{arm}"
                if args.only and label not in args.only:
                    continue
                cmd = [
                    sys.executable,
                    "-u",
                    "-m",
                    "hp_rag.cli",
                    "--offline",
                    "--profile",
                    "benchmark",
                    "benchmark",
                    f"evaluation/{name}.json",
                    "--storage",
                    "fp32",
                    "--colbert-pool",
                    "0",
                    "--split",
                    split,
                    "--experiments",
                    arm,
                ]
                if ids:
                    cmd += ["--ids", *map(str, ids)]
                print(label, flush=True)
                with (
                    (folder / f"{label}.log").open("w", encoding="utf8") as log,
                    (folder / f"{label}.out").open("w", encoding="utf8") as out,
                ):
                    result = subprocess.run(cmd, env=env, stdout=out, stderr=log)
                if result.returncode:
                    failures.append(label)
                    print("Review", label, result.returncode, flush=True)
                    if not (folder / f"{label}.out").stat().st_size:
                        raise RuntimeError(f"Preflight failed. See {label}.log")
        print("Finished", json.dumps(failures), flush=True)
    finally:
        stop.set()
        thread.join(10)


if __name__ == "__main__":
    main()
