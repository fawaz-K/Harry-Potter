"""CLI wiring and experiment runner. Per-question reports never contain book text."""

import asyncio
import json
import time
import uuid

from pydantic import BaseModel

from .config import digest
from .conversation import saver
from .evaluation import aggregate, dataset, grade, manifest, metrics, ranked, usage
from .gemini import QuotaError
from .knowledge import build
from .orchestration import Assistant
from .query import Query, Scope
from .retrieval import BRANCHES, search


class Intent(BaseModel):
    preserved: bool


def measure(client, name, model, q):
    scope = Scope(book_ids=q["books"], chapter_numbers=q["chapters"])
    query = Query(
        query_id="raw",
        query=q["question"],
        route="filtered" if scope.qdrant() else "global",
        filters=scope,
    )
    vector = model.encode([query.query])[0]
    row = {}
    for branch in (*BRANCHES, "hybrid"):
        hits, elapsed = search(
            client, name, query, vector, BRANCHES if branch == "hybrid" else (branch,)
        )
        row[branch + "_seconds"] = elapsed
        row[branch + "_count"] = len(hits)
        row.update(
            {
                f"{branch}_{k}@30": v
                for k, v in metrics([p.payload for p in hits], q["spans"], 30).items()
            }
        )
    return row


def score(app, q, llm, model):
    result = app.run(q["question"], str(uuid.uuid4()), q["history"])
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
        trace=result["trace"],
        stage_seconds=result["timings"],
        citations=refs,
        answer=result["answer"]["answer"],
        analysis=a,
    )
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
        if result["verified"]:
            row.update(asyncio.run(grade(llm, model, q, row["answer"], result["context"])))
    return row


def execute(args, cfg, version, chapters, exp, name, client, store, model, llm, ranker):
    cmd = args.command
    if cmd in ("raptor", "graph"):
        print(json.dumps(dict(kind=cmd, count=build(cmd, name, client, store, model, llm, cfg))))
        return
    checkpoint = saver(cfg) if cmd in ("query", "chat") else None
    ext = getattr(args, "extensions", None)
    diagnostic = getattr(args, "diagnostic", None)
    app = Assistant(
        cfg, chapters, name, client, store, model, llm, ranker, checkpoint, ext, diagnostic
    )
    if checkpoint:
        try:
            while True:
                question = (
                    args.question if cmd == "query" else input("Question (/quit to exit)> ").strip()
                )
                if not question or question == "/quit":
                    break
                result = app.run(question, args.thread)
                print(
                    json.dumps(
                        dict(
                            thread=args.thread,
                            **result["answer"],
                            sources=result["references"],
                            failure=result["failure"],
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
        experiment=exp,
        build=name,
        mode=cmd,
        diagnostic=diagnostic,
        extensions=ext,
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
            row = (
                measure(client, name, model, q) if cmd == "benchmark" else score(app, q, llm, model)
            )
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
        if row.get("failure") in (QuotaError.__name__, "RuntimeError"):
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
