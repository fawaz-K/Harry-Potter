"""Edition-bound gold spans, rank metrics, RAGAS and private reproducibility logs."""

import json
import math
import os
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import psutil

from .config import digest


def dataset(path, version, chapters, split):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["version"] != version:
        raise ValueError("Gold offsets belong to a different corpus")
    lengths = {ch.source_id: len(ch.text) for ch in chapters}
    seen = set()
    for item in data["questions"]:
        if item["id"] in seen or item["split"] not in ("dev", "test"):
            raise ValueError("Duplicate or invalid question")
        seen.add(item["id"])
        for s in item["spans"]:
            if not 0 <= s["start"] < s["end"] <= lengths[s["source_id"]]:
                raise ValueError("Invalid gold span")
    return [q for q in data["questions"] if q["split"] == split]


def metrics(rows, gold, k):
    """At least half the gold characters must overlap. One gain per novel gold hit."""
    if not gold:
        return {}
    found = set()
    gains = []
    for r in rows[:k]:
        hits = {
            i
            for i, g in enumerate(gold)
            if r["source_id"] == g["source_id"]
            and 2 * (min(g["end"], r["end"]) - max(g["start"], r["start"])) >= g["end"] - g["start"]
        }
        gains.append(int(bool(hits - found)))
        found.update(hits)

    def dcg(v):
        return sum(x / math.log2(i + 2) for i, x in enumerate(v))

    return dict(
        recall=len(found) / len(gold),
        precision=sum(gains) / k,
        mrr=1 / (1 + gains.index(1)) if any(gains) else 0,
        ndcg=dcg(gains) / dcg([1] * min(k, len(gold))),
    )


def ranked(items, key):
    # Round-robin among within-query ranks, deduplicating the same child.
    ordered = sorted(
        (m[key], q, cid)
        for cid, item in items.items()
        for q, m in item["matches"].items()
        if key in m
    )
    return [items[cid]["child"] for cid in dict.fromkeys(cid for _, _, cid in ordered)]


def manifest(cfg, version, **extra):
    root = Path(__file__).parent
    return dict(
        timestamp=datetime.now(timezone.utc).isoformat(),
        corpus=version,
        config=cfg.model_dump(mode="json"),
        packages={
            p.metadata["Name"]: p.version for p in metadata.distributions() if p.metadata["Name"]
        },
        source_hash=digest({p.name: p.read_text(encoding="utf-8") for p in root.glob("*.py")}),
        seed=cfg.seed,
        server="1.17.0",
        **extra,
    )


def usage(cfg):
    return dict(
        rss=psutil.Process().memory_info().rss,
        free_disk=psutil.disk_usage(str(cfg.root.resolve())).free,
    )


def aggregate(rows):
    if not rows:
        return {}
    numeric = {
        k
        for row in rows
        for k, v in row.items()
        if isinstance(v, (int, float)) and k not in {"id", "started_at", "finished_at"}
    }
    stats = {k: float(np.mean([row[k] for row in rows if k in row])) for k in numeric}
    for key in ("seconds", "dense_seconds", "sparse_seconds", "colbert_seconds", "hybrid_seconds"):
        values = [r[key] for r in rows if key in r]
        if values:
            for p in (50, 95):
                stats[f"{key}_p{p}"] = float(np.percentile(values, p))
    return stats


def judges(llm, bge):
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    from ragas.embeddings import BaseRagasEmbedding
    from ragas.llms import InstructorBaseRagasLLM
    from ragas.metrics.collections import AnswerCorrectness, AnswerRelevancy, Faithfulness

    class Judge(InstructorBaseRagasLLM):
        def generate(self, prompt, response_model, **kwargs):
            return llm.ask(
                "Evaluate using these RAGAS instructions and inputs.",
                str(prompt),
                response_model,
                flash=True,
                limit=min(4096, llm.cfg.output_tokens)
                if hasattr(llm, "cfg") and llm.cfg.local
                else 4096,
            )

        async def agenerate(self, prompt, response_model, **kwargs):
            return self.generate(prompt, response_model)

    class Local(BaseRagasEmbedding):
        def embed_text(self, text, **kwargs):
            return bge.encode([text])[0].dense.tolist()

        async def aembed_text(self, text, **kwargs):
            return self.embed_text(text)

    judge = Judge()
    emb = Local()
    return (
        Faithfulness(llm=judge),
        AnswerRelevancy(llm=judge, embeddings=emb),
        AnswerCorrectness(llm=judge, embeddings=emb),
    )


async def grade(llm, model, q, answer, context):
    faith, relevance, correct = judges(llm, model)
    common = dict(user_input=q["question"], response=answer)
    return dict(
        faithfulness=(
            await faith.ascore(**common, retrieved_contexts=[x["text"] for x in context])
        ).value,
        relevance=(await relevance.ascore(**common)).value,
        correctness=(await correct.ascore(**common, reference=q["reference"])).value,
    )
