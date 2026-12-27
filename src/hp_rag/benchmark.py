"""Paired experiments, scored against edition spans without a generative judge."""

import json
import time
import uuid

import psutil

from .config import Settings, digest
from .evaluation import aggregate, dataset, manifest, usage
from .maintenance import size
from .migration import search_collection
from .models import BGE, CrossEncoder, release
from .orchestration import Assistant
from .providers import Providers
from .runtime import score


class SharedScores:
    """Reuse only identical cross-encoder pairs in this comparison."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.cache = {}

    def scores(self, pairs):
        keys = [digest(pair) for pair in pairs]
        missing = {k: p for k, p in zip(keys, pairs) if k not in self.cache}
        if missing:
            encoder = getattr(self, "model", None) or CrossEncoder(self.cfg)
            scores = encoder.scores(list(missing.values()))
            self.cache.update(zip(missing, scores, strict=True))
            if not self.cfg.release_models:
                self.model = encoder
        return [self.cache[k] for k in keys]


def compare(args, cfg, version, chapters, name, client, store):
    if "A" in args.experiments and (
        cfg.offline or cfg.llm_provider not in {"gemini", "openai", "groq", "nvidia"}
    ):
        raise ValueError("A requires explicitly selecting a cloud provider with offline disabled")
    questions = dataset(args.questions, version, chapters, args.split)
    if args.ids:
        questions = [q for q in questions if q["id"] in args.ids]
        if {q["id"] for q in questions} != set(args.ids):
            raise ValueError("Unknown question in split")
    if not questions:
        raise ValueError("Empty dataset")
    physical = search_collection(client, cfg, name)
    if client.get_collection(physical).status != "green":
        raise ValueError("Wait for Qdrant to finish optimizing the selected collection")
    collection_path = cfg.qdrant_storage / physical
    folder = cfg.root / "runs" / str(uuid.uuid4())
    folder.mkdir(parents=True)
    print(folder, flush=True)
    shared = getattr(args, "share_scores", False) and cfg.performance_profile != "benchmark"
    ranker = SharedScores(cfg) if shared else CrossEncoder(cfg)
    model = BGE(cfg)
    rows = []
    process = psutil.Process()
    for label in args.experiments:
        env = dict(
            raptor_enabled=label in "CEF",
            graph_enabled=label in "DEF",
            strategy="auto" if label == "F" else "enabled",
            task_providers={},
            llm_provider=cfg.llm_provider if label == "A" else "qwen",
            offline=label != "A",
        )
        if getattr(args, "answer_model", None):
            if label == "A":
                raise ValueError("Local model comparison requires a local arm")
            env.update(task_providers={"answer": "ollama"}, ollama_model=args.answer_model)
        if getattr(args, "whole_answer", False):
            env["verify_claims"] = False
        settings = Settings(**(dict(cfg) | env))
        if label == "F":
            from .indexes import active_id

            with_profiles = Providers(settings)
            try:
                if not all(
                    active_id(settings, with_profiles, k, name) for k in ("raptor", "graph")
                ):
                    raise ValueError("Automatic benchmark requires both published indexes")
            finally:
                with_profiles.close()
        meta = manifest(
            settings,
            version,
            build=name,
            dataset=digest(questions),
            question_ids=[q["id"] for q in questions],
            vector_collection=physical,
            collection_bytes=size(collection_path) if collection_path.is_dir() else None,
            colbert_pool=cfg.colbert_pool,
            vector_storage=cfg.vector_storage,
            requested_arms=args.experiments,
            experiment=label,
            shared_pair_cache=shared,
            performance_profile=cfg.performance_profile,
            cold_vectors=cfg.cold_vectors,
            precision_requested=dict(embed_fp16=cfg.embed_fp16, rerank_fp16=cfg.rerank_fp16),
            manual_review="pending",
        )
        llm = Providers(settings)
        try:
            if label != "A":
                meta["answer_identity"] = llm.for_task("answer").identity
            (folder / f"{label}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            app = Assistant(settings, chapters, name, client, store, model, llm, ranker)
            for q in questions:
                started_at = time.time()
                start = time.perf_counter()
                cpu = process.cpu_times()
                calls, tokens, valid, invalid = llm.calls, llm.tokens, llm.valid, llm.invalid
                prior = {
                    key: len(getattr(provider, "events", [])) for key, provider in llm.pool.items()
                }
                try:
                    row = score(app, q, llm, model, judge=False)
                except Exception as exc:
                    row = dict(failure=type(exc).__name__)
                if settings.release_models and settings.provider_for(
                    "analysis"
                ) != settings.provider_for("answer"):
                    llm.unload()
                events = (
                    [
                        event
                        for key, provider in llm.pool.items()
                        for event in getattr(provider, "events", [])[prior.get(key, 0) :]
                    ]
                    if label != "A"
                    else []
                )
                after = process.cpu_times()
                row.update(
                    experiment=label,
                    id=q["id"],
                    category=q["type"],
                    started_at=started_at,
                    finished_at=time.time(),
                    seconds=time.perf_counter() - start,
                    cpu_seconds=after.user + after.system - cpu.user - cpu.system,
                    tokens=llm.tokens - tokens,
                    calls=llm.calls - calls,
                    events=events,
                    **usage(settings),
                )
                if events:
                    accepted = llm.valid - valid
                    row.update(
                        validation_rate=accepted / max(1, accepted + llm.invalid - invalid),
                        max_model_vram=max(e["vram"] for e in events),
                    )
                rows.append(row)
                with (folder / "results.jsonl").open("a", encoding="utf-8") as out:
                    out.write(json.dumps(row) + "\n")
                print(
                    label, q["id"], round(row["seconds"], 1), row.get("failure", "ok"), flush=True
                )
        finally:
            release(model)
            release(ranker)
            if settings.release_models:
                llm.unload()
            llm.close()
    report = {
        label: aggregate([r for r in rows if r["experiment"] == label])
        for label in args.experiments
    }
    (folder / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    groups = {
        label: {
            group: aggregate(
                [
                    r
                    for r in rows
                    if r["experiment"] == label
                    and (r["category"] == "synthetic_attribution") == synthetic
                ]
            )
            for group, synthetic in (("curated", False), ("synthetic_attribution", True))
        }
        for label in args.experiments
    }
    (folder / "by_group.json").write_text(json.dumps(groups, indent=2), encoding="utf-8")
    if any(r.get("failure") for r in rows):
        raise RuntimeError("Benchmark incomplete. See private results.")
