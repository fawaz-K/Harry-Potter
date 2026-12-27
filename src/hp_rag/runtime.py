"""Chat and evaluation. Per-question reports never contain book text."""

import asyncio
import json
import logging
import os
import time
import uuid

from pydantic import BaseModel

from .chat import ChatSession
from .config import digest
from .conversation import saver
from .evaluation import aggregate, dataset, grade, manifest, metrics, ranked, usage
from .gemini import GeminiDisabledError, QuotaError
from .orchestration import Assistant
from .providers import task


class Intent(BaseModel):
    preserved: bool


def score(app, q, llm, model, *, judge=True):
    result = app.run(q["question"], str(uuid.uuid4()), q["history"])
    if judge:
        llm = task(llm, "evaluation")
    if result["failure"]:
        return dict(failure=result["failure"])
    a = result["analysis"]
    refs = result["references"]
    filters = [r["filters"] for r in a["retrieval_queries"]]
    row = dict(
        domain_correct=a["domain"] == q["domain"],
        filters_correct=set(q["books"]) == {b for f in filters for b in f["book_ids"]}
        and set(q["chapters"]) == {ch for f in filters for ch in f["chapter_numbers"]},
        abstention_correct=(not result["verified"]) == (not q["spans"]),
        partial=result.get("partial", False),
        verified_complete=result["verified"] and not result.get("partial", False),
        trace=result["trace"],
        stage_seconds=result["timings"],
        performance=result.get("performance", {}),
        citations=refs,
        answer=result["answer"]["answer"],
        analysis=a,
    )
    if judge:
        row["intent_preserved"] = llm.ask(
            "Does this analysis preserve the user's intent, references and scope without adding facts?",
            dict(question=q["question"], analysis=a, history=q["history"]),
            Intent,
            flash=True,
        ).preserved
    for label, rows, k in [
        ("retrieval", ranked(result["candidates"], "rank"), 30),
        ("rerank", ranked(result["selected"], "rerank"), 5),
    ]:
        row.update(
            {f"{label}_{key}@{k}": value for key, value in metrics(rows, q["spans"], k).items()}
        )
    if q["spans"]:
        row["citation_completeness"] = metrics(refs, q["spans"], max(1, len(refs)))["recall"]
        row["citation_accuracy"] = sum(
            metrics([r], q["spans"], 1)["precision"] for r in refs
        ) / max(1, len(refs))
        if judge and result["verified"]:
            row.update(asyncio.run(grade(llm, model, q, row["answer"], result["context"])))
    return row


def execute(args, cfg, version, chapters, name, client, store, model, llm, ranker):
    cmd = args.command
    checkpoint = saver(cfg) if cmd in ("query", "chat") else None
    session = None
    if checkpoint:
        session = ChatSession(
            model,
            ranker,
            preload=not cfg.release_models
            and cfg.device.startswith("cuda")
            and os.getenv("HF_HUB_OFFLINE") == "1",
        )
    app = Assistant(
        cfg,
        chapters,
        name,
        client,
        store,
        model,
        llm,
        ranker,
        checkpoint,
        session=session,
    )
    if checkpoint:
        try:
            while True:
                question = (
                    args.question if cmd == "query" else input("Question (/quit to exit)> ").strip()
                )
                if not question or question == "/quit":
                    break
                start = time.perf_counter()
                waits, backoff, calls = llm.wait_seconds, llm.backoff_seconds, llm.calls
                result = app.run(question, args.thread)
                logging.getLogger(__name__).info(
                    "Turn %.1fs | %s requests %d | local rate wait %.1fs | backoff %.1fs | %s",
                    time.perf_counter() - start,
                    llm.provider,
                    llm.calls - calls,
                    llm.wait_seconds - waits,
                    llm.backoff_seconds - backoff,
                    " ".join(
                        f"{stage}={result['timings'][stage]:.1f}s"
                        for stage in dict.fromkeys(result["trace"])
                        if stage in result["timings"]
                    ),
                )
                print(
                    json.dumps(
                        dict(
                            thread=args.thread,
                            **result["answer"],
                            sources=result["references"],
                            performance=result["performance"],
                            partial=result.get("partial", False),
                            strategies=sorted(
                                {
                                    kind
                                    for item in result["candidates"].values()
                                    for m in item["matches"].values()
                                    for kind in m.get("ranks", {"hybrid": m["rank"]})
                                }
                            ),
                            failure=result["failure"],
                            failure_stage=result["failure_stage"],
                        ),
                        ensure_ascii=False,
                    )
                )
                if cmd == "query":
                    break
        finally:
            checkpoint.conn.close()
        return
    questions = dataset(args.questions, version, chapters, args.split)
    folder = cfg.root / "runs" / str(uuid.uuid4())
    folder.mkdir(parents=True)
    meta = manifest(
        cfg,
        version,
        build=name,
        mode=cmd,
        split=args.split,
        dataset=digest(questions),
        manual_review="pending",
        start=usage(cfg),
    )
    (folder / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    rows = []
    for q in questions:
        start = time.perf_counter()
        tokens, calls = llm.tokens, llm.calls
        try:
            row = score(app, q, llm, model)
        except Exception as exc:
            row = dict(failure=type(exc).__name__)
        row.update(
            id=q["id"],
            seconds=time.perf_counter() - start,
            tokens=llm.tokens - tokens,
            api_calls=llm.calls - calls,
            cost_usd=0 if llm.calls == calls else None,
            **usage(cfg),
        )
        rows.append(row)
        with (folder / "results.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(row) + "\n")
        if row.get("failure") in (
            GeminiDisabledError.__name__,
            QuotaError.__name__,
            "RuntimeError",
        ):
            break
    report = dict(
        total=len(questions),
        attempted=len(rows),
        failures=sum("failure" in r for r in rows),
        metrics=aggregate(rows),
    )
    (folder / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(dict(folder=str(folder), **report)))
    if report["failures"]:
        raise RuntimeError("Evaluation incomplete. Inspect the private run folder.")
