"""Command line entry point. No model loading for validation or inspection."""

import argparse
import json
import logging
import uuid
from pathlib import Path

from qdrant_client import QdrantClient

from .config import COLLECTIONS, Settings
from .gemini import Gemini
from .ingest import fixture, load
from .models import BGE, CrossEncoder
from .storage import Store, build_id, ingest, inspect


def main():
    parser = argparse.ArgumentParser(prog="hp")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare").add_argument("pdf", type=Path)
    sub.add_parser("fixture")
    sub.add_parser("validate")
    sub.add_parser("reset").add_argument("thread")
    sub.add_parser("new")
    for name in (
        "ingest",
        "inspect",
        "status",
        "query",
        "chat",
        "evaluate",
        "benchmark",
        "raptor",
        "graph",
    ):
        cmd = sub.add_parser(name)
        cmd.add_argument(
            "--experiment",
            required=True,
            choices=list(COLLECTIONS)
            + (["all"] if name in ("ingest", "evaluate", "benchmark") else []),
        )
        if name == "query":
            cmd.add_argument("question")
        if name in ("query", "chat"):
            cmd.add_argument("--thread", default=str(uuid.uuid4()))
        if name in ("evaluate", "benchmark"):
            cmd.add_argument("questions", type=Path)
            cmd.add_argument("--split", choices=["dev", "test"], default="dev")
            if name == "evaluate":
                cmd.add_argument(
                    "--diagnostic", choices=["raw", "dense", "sparse", "colbert", "no-rerank"]
                )
        if name in ("query", "chat", "evaluate"):
            cmd.add_argument("--extensions", choices=["raptor", "graph", "both"])
    args = parser.parse_args()
    cfg = Settings()
    logging.basicConfig(format="%(message)s", level=logging.WARNING)
    logging.getLogger("hp_rag").setLevel(logging.INFO)
    cfg.root.mkdir(parents=True, exist_ok=True)
    folder = cfg.root / "corpus"
    cmd = args.command
    if cmd == "new":
        print(uuid.uuid4())
        return
    if cmd == "reset":
        from .conversation import reset

        reset(cfg, args.thread)
        return
    if cmd == "fixture":
        if (folder / "manifest.json").exists():
            parser.error("Use a separate empty ROOT")
        fixture(folder)
    if cmd == "prepare":
        from .omnibus import split

        split(args.pdf, folder)
    version, chapters = load(folder / "manifest.json")
    if cmd in ("prepare", "validate", "fixture"):
        print(
            json.dumps(
                dict(
                    corpus_version=version,
                    chapters=len(chapters),
                    characters=sum(len(c.text) for c in chapters),
                )
            )
        )
        return
    if cmd == "status":
        import sqlite3

        name = build_id(cfg, version, args.experiment)
        with sqlite3.connect(cfg.root / "parents.sqlite") as db:
            rows = (
                db.execute("SELECT stats FROM progress WHERE build=?", (name,)).fetchall()
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='progress'").fetchone()
                else []
            )
        print(
            json.dumps(
                dict(
                    build=name,
                    completed_sections=len(rows),
                    sections=len(chapters),
                    completed_children=sum(len(json.loads(r[0])) for r in rows),
                )
            )
        )
        return
    client = QdrantClient(url=cfg.qdrant_url, timeout=cfg.timeout)
    if client.info().version != "1.17.0":
        raise RuntimeError("Expected Qdrant 1.17.0")
    store, model, llm, ranker = Store(cfg.root), BGE(cfg), Gemini(cfg), CrossEncoder(cfg)
    for exp in COLLECTIONS if args.experiment == "all" else [args.experiment]:
        name = build_id(cfg, version, exp)
        from .evaluation import manifest

        run = cfg.root / "runs" / str(uuid.uuid4())
        run.mkdir(parents=True)
        meta = manifest(cfg, version, experiment=exp, build=name, mode=cmd)
        (run / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if cmd == "ingest":
            report = ingest(client, store, model, llm, cfg, version, chapters, exp)
            (run / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report))
            continue
        if not any(
            a.alias_name == COLLECTIONS[exp] and a.collection_name == name
            for a in client.get_aliases().aliases
        ):
            raise RuntimeError(f"Run ingest for {exp} with current corpus/config first")
        if cmd == "inspect":
            print(json.dumps(inspect(client, store, name, version)))
            continue
        from .runtime import execute

        execute(args, cfg, version, chapters, exp, name, client, store, model, llm, ranker)


if __name__ == "__main__":
    main()
