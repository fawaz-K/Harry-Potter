"""Join per-turn hardware samples to benchmark rows and independent manual ratings."""

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path

ARMS = dict(
    B="Hybrid", C="Hybrid + RAPTOR", D="Hybrid + GraphRAG", E="Hybrid + both", F="Automatic"
)
LABELS = {"correct", "partial", "incorrect", "abstained", "error"}


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load(folder):
    with (folder / "samples.csv").open(encoding="utf8") as src:
        samples = [{k: float(v) for k, v in s.items()} for s in csv.DictReader(src)]
    for file in sorted(folder.glob("*.out")):
        lines = file.read_text(encoding="utf8").splitlines()
        if not lines:
            continue
        results = Path(lines[0]) / "results.jsonl"
        if not results.exists():
            continue
        for line in results.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            valid = [s for s in samples if row["started_at"] <= s["time"] <= row["finished_at"]]
            yield row, valid, file.stem.rsplit("-", 1)[0]


def summary(items):
    times = sorted(d["seconds"] for d in items)
    labels = Counter(d["rating"] for d in items)

    def avg(key):
        values = [d[key] for d in items if d[key] is not None]
        return round(statistics.mean(values), 3) if values else None

    def peak(key):
        return max((d[key] for d in items if d[key] is not None), default=None)

    n = sum(d["samples"] for d in items)
    gpu = sum(d["gpu_sum"] for d in items)
    return dict(
        turns=len(items),
        correct=labels["correct"],
        partial=labels["partial"],
        incorrect=labels["incorrect"],
        abstained=labels["abstained"],
        errors=labels["error"],
        accuracy_pct=round(100 * labels["correct"] / len(items), 1)
        if not labels["pending"]
        else None,
        mean_s=avg("seconds"),
        median_s=round(statistics.median(times), 2),
        p95_s=times[math.ceil(0.95 * len(items)) - 1],
        wall_s=round(sum(times), 1),
        gpu_mean_pct=round(gpu / n, 2) if n else None,
        gpu_peak_pct=peak("gpu_peak_pct"),
        vram_peak_mib=peak("vram_peak_mib"),
        ram_peak_mib=peak("ram_peak_mib"),
        ram_peak_pct=peak("ram_peak_pct"),
        process_peak_end_mib=peak("process_end_mib"),
        retrieval_recall=avg("retrieval"),
        rerank_recall=avg("rerank"),
        citation_recall=avg("citation"),
        samples=n,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--ratings", type=Path)
    args = parser.parse_args()
    ratings = {}
    if args.ratings:
        with args.ratings.open(encoding="utf8") as stream:
            for r in csv.DictReader(stream):
                key = r["arm"], int(r["id"])
                if key in ratings or r["rating"] not in LABELS:
                    raise ValueError(key)
                ratings[key] = r["rating"]
    rows = []
    seen = set()
    for row, samples, group in load(args.folder):
        arm = row["experiment"]
        key = arm, row["id"]
        if key in seen:
            raise ValueError(key)
        seen.add(key)
        perf = row.get("performance", {})

        def peak(metric, batch=samples):
            return max((s[metric] for s in batch), default=None)

        rows.append(
            dict(
                arm=arm,
                group=group,
                id=row["id"],
                rating=ratings.get(key, "error" if row.get("failure") else "pending"),
                seconds=round(row["seconds"], 3),
                samples=len(samples),
                gpu_sum=sum(s["gpu_pct"] for s in samples),
                gpu_peak_pct=peak("gpu_pct"),
                vram_peak_mib=peak("vram_mib"),
                ram_peak_mib=peak("ram_mib"),
                ram_peak_pct=peak("ram_pct"),
                process_end_mib=round(row["rss"] / 2**20, 1),
                retrieval=row.get("retrieval_recall@30"),
                rerank=row.get("rerank_recall@5"),
                citation=row.get("citation_completeness"),
                searched=" ".join(perf.get("searched", [])),
                cited=" ".join(perf.get("cited", [])),
                sources=" ".join(r["source_id"] for r in row.get("citations", [])),
                failure=row.get("failure", ""),
            )
        )
    if args.ratings and (any(r["rating"] == "pending" for r in rows) or set(ratings) - seen):
        raise ValueError("Review must match the benchmark")
    if not rows:
        raise ValueError("No results")
    report = []
    for group in [
        "all",
        "paired",
        "lockhart-dev",
        "sirius-dev",
        "characters-dev",
        "characters-test",
        "edition-dev",
        "edition-test",
    ]:
        for arm, label in ARMS.items():
            items = [
                r
                for r in rows
                if r["arm"] == arm
                and (
                    group == "all"
                    or r["group"] == group
                    or (group == "paired" and r["group"] != "lockhart-dev")
                )
            ]
            if items:
                report.append(dict(group=group, arm=arm, configuration=label, **summary(items)))
    write(args.folder / "turns.csv", rows)
    write(args.folder / "comparison.csv", report)
    print(
        len(rows),
        "turns",
        len(seen),
        "distinct pairs",
        sum(not r["samples"] for r in rows),
        "unsampled",
    )


if __name__ == "__main__":
    main()
