"""Command line entry point. No model loading for validation or inspection."""

import argparse
import json
import logging
import uuid
from pathlib import Path

from qdrant_client import QdrantClient

from .config import COLLECTION, Settings
from .gemini import Gemini
from .ingest import load
from .models import BGE, CrossEncoder
from .openai_provider import OpenAIModel
from .storage import Store, build_id, ingest, inspect


def build_parser():
    parser = argparse.ArgumentParser(prog="hp-rag")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare").add_argument("pdf", type=Path)
    sub.add_parser("validate")
    sub.add_parser("reset").add_argument("thread")
    sub.add_parser("new")
    for name in ("ingest", "inspect", "status"):
        sub.add_parser(name)
    for name in ("query", "chat"):
        cmd = sub.add_parser(name)
        if name == "query":
            cmd.add_argument("question")
        cmd.add_argument("--thread", default=str(uuid.uuid4()))
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("questions", type=Path)
    evaluate.add_argument("--split", choices=["dev", "test"], default="dev")
    return parser


def main():
    parser = build_parser()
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
    if cmd == "prepare":
        from .omnibus import split

        split(args.pdf, folder)
    manifest_path = folder / "manifest.json"
    if not manifest_path.is_file():
        parser.error(f"Missing {manifest_path}. See Prepare the books in README.md.")
    version, chapters = load(manifest_path)
    if cmd in ("prepare", "validate"):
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
    name = build_id(cfg, version)
    if cmd == "status":
        import sqlite3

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
    store = Store(cfg.root)
    if cmd == "ingest":
        from .evaluation import manifest

        run = cfg.root / "runs" / str(uuid.uuid4())
        run.mkdir(parents=True)
        meta = manifest(cfg, version, build=name, mode=cmd)
        (run / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        report = ingest(client, store, BGE(cfg), cfg, version, chapters)
        (run / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report))
        return
    if not any(
        a.alias_name == COLLECTION and a.collection_name == name
        for a in client.get_aliases().aliases
    ):
        raise RuntimeError("Run hp-rag ingest for the current corpus and settings first")
    if cmd == "inspect":
        print(json.dumps(inspect(client, store, name, version, chapters)))
        return
    from .runtime import execute

    llm = OpenAIModel(cfg) if cfg.llm_provider == "openai" else Gemini(cfg)
    try:
        if cfg.llm_provider == "openai":
            llm.connect()
        execute(args, cfg, version, chapters, name, client, store, BGE(cfg), llm, CrossEncoder(cfg))
    finally:
        llm.db.close()
        if llm.client is not None:
            llm.client.close()


if __name__ == "__main__":
    main()
