"""Compare paired local experiments without loading models or contacting services."""

import argparse
import json
from pathlib import Path
from statistics import mean, median


def load(folder):
    rows = {}
    meta = {}
    for line in (folder / "results.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        arm = row["experiment"]
        key = arm, row["id"]
        if key in rows or row.get("failure"):
            raise ValueError(f"Duplicate or failed result {key}")
        rows[key] = row
        if arm not in meta:
            manifest = json.loads((folder / f"{arm}.json").read_text(encoding="utf-8"))
            if manifest.get("shared_pair_cache") or not manifest.get("cold_vectors"):
                raise ValueError("Use independent scores and --cold-vectors for timing gates")
            meta[arm] = [
                manifest[k] for k in ("corpus", "build", "dataset", "seed", "question_ids")
            ]
    for arm, values in meta.items():
        manifest = json.loads((folder / f"{arm}.json").read_text(encoding="utf-8"))
        if set(manifest.get("requested_arms", meta)) != set(meta):
            raise ValueError("Incomplete run")
        if sorted(values[-1]) != sorted(qid for label, qid in rows if label == arm):
            raise ValueError("Incomplete run")
    if not rows:
        raise ValueError("Missing results")
    return rows, meta


def compare(before, after, *, storage=False):
    base, meta = load(before)
    trial, other = load(after)
    if base.keys() != trial.keys() or meta != other:
        raise ValueError("Different arms, questions, corpus or seed")
    report = {}
    for arm in sorted(meta):
        keys = [k for k in base if k[0] == arm and base[k]["category"] != "synthetic_attribution"]
        if not keys:
            raise ValueError("Curated questions are required for quality gates")
        result = {"questions": len(keys), "regressions": []}
        if storage:
            manifests = [
                json.loads((folder / f"{arm}.json").read_text(encoding="utf-8"))
                for folder in (before, after)
            ]

            def control(manifest):
                return (
                    manifest["source_hash"],
                    manifest.get("answer_identity"),
                    {
                        k: v
                        for k, v in manifest["config"].items()
                        if k not in {"vector_storage", "colbert_pool"}
                    },
                )

            if (
                control(manifests[0]) != control(manifests[1])
                or manifests[0]["vector_storage"] != "fp32"
                or manifests[0]["colbert_pool"] != 0
            ):
                raise ValueError("Use a full FP32 baseline and matching non-storage settings")

            def stats(rows, manifest):
                native = [
                    rows[k]["performance"]["native_query_s"]
                    for k in keys
                    if "native_query_s" in rows[k]["performance"]
                ]
                if not native:
                    raise ValueError("Missing native query measurements")
                return dict(
                    collection=manifest["vector_collection"],
                    bytes=manifest["collection_bytes"],
                    pool=manifest["colbert_pool"],
                    median_native_s=median(native),
                    native_turns=len(native),
                )

            result["baseline"] = stats(base, manifests[0])
            result["candidate"] = stats(trial, manifests[1])
            result["manual_review_ids"] = [
                qid
                for label, qid in keys
                if any(
                    base[label, qid][key] != trial[label, qid][key]
                    for key in ("answer", "citations")
                )
            ]
        for field in ("seconds", "rerank"):
            if field == "rerank" and any(
                ("rerank" in base[k]["stage_seconds"]) != ("rerank" in trial[k]["stage_seconds"])
                for k in keys
            ):
                result["regressions"].append("reranking coverage changed")
                continue

            def timing(rows):
                return median(
                    rows[k]["seconds"] if field == "seconds" else rows[k]["stage_seconds"]["rerank"]
                    for k in keys
                    if field == "seconds" or "rerank" in base[k]["stage_seconds"]
                )

            if field == "rerank" and not any(field in base[k]["stage_seconds"] for k in keys):
                result["regressions"].append("missing reranking measurements")
                continue
            old, new = timing(base), timing(trial)
            reduction = 1 - new / old if old else 0
            result[field] = dict(baseline=old, candidate=new, reduction=reduction)
            if not storage and reduction < (0.70 if field == "seconds" else 0.80):
                result["regressions"].append(field + " target missed")
        for metric in (
            "retrieval_recall@30",
            "rerank_recall@5",
            "citation_accuracy",
            "citation_completeness",
            "abstention_correct",
            "filters_correct",
            "domain_correct",
        ):
            valid = [k for k in keys if metric in base[k]]
            if not valid or any(metric not in trial[k] for k in valid):
                result["regressions"].append("missing " + metric)
                continue
            delta = mean(trial[k][metric] - base[k][metric] for k in valid)
            result[metric + "_delta"] = delta
            if delta < (-0.010000001 if "recall" in metric else 0):
                result["regressions"].append(metric)
        report[arm] = result
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--storage",
        action="store_true",
        help="Check quality and report storage and search costs separately",
    )
    args = parser.parse_args()
    report = compare(args.baseline, args.candidate, storage=args.storage)
    print(json.dumps(report, indent=2))
    raise SystemExit(int(any(r["regressions"] for r in report.values())))
