"""Command line entry point. No model loading for validation or inspection."""

import argparse
import json
import logging
import uuid
from pathlib import Path

from qdrant_client import QdrantClient

from .config import COLLECTION, Settings
from .ingest import load
from .models import BGE, CrossEncoder
from .providers import Providers
from .storage import Store, build_id, ingest, inspect


def build_parser():
    parser = argparse.ArgumentParser(prog="hp-rag")
    parser.add_argument("--provider", choices=["qwen", "ollama", "openai", "gemini", "groq", "nvidia"])
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--profile", choices=["accuracy", "balanced", "fast", "benchmark"])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare").add_argument("pdf", type=Path)
    sub.add_parser("validate")
    sub.add_parser("reset").add_argument("thread")
    sub.add_parser("new")
    sub.add_parser("storage")
    migration = sub.add_parser("migrate")
    migration.add_argument("variant", choices=["fp16", "colbert16"])
    migration.add_argument("--apply", action="store_true")
    maintenance = sub.add_parser("maintain")
    maintenance.add_argument("kind", choices=["threads", "auxiliary", "vectors"])
    maintenance.add_argument("--apply", action="store_true")
    index = sub.add_parser("index")
    index.add_argument("kind", choices=["raptor", "graph", "both"])
    for name in ("ingest", "inspect", "status"):
        sub.add_parser(name)
    for name in ("query", "chat"):
        cmd = sub.add_parser(name)
        if name == "query":
            cmd.add_argument("question")
        cmd.add_argument("--thread", default=str(uuid.uuid4()))
        cmd.add_argument("--stream-draft", action="store_true")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("questions", type=Path)
    evaluate.add_argument("--split", choices=["dev", "test"], default="dev")
    bench = sub.add_parser("benchmark")
    bench.add_argument("questions", type=Path)
    bench.add_argument("--split", choices=["dev", "test"], default="dev")
    bench.add_argument("--ids", nargs="+", type=int)
    bench.add_argument("--experiments", nargs="+", choices=list("ABCDEF"), default=list("BCDEF"))
    bench.add_argument("--cold-vectors", action="store_true")
    bench.add_argument("--share-scores", action="store_true")
    bench.add_argument("--storage", choices=["fp32", "fp16", "colbert16"])
    bench.add_argument("--colbert-pool", type=int)
    bench.add_argument(
        "--answer-model", help="Installed local Ollama tag for answers and verification only"
    )
    bench.add_argument(
        "--whole-answer", action="store_true", help="Compare with whole-answer verification"
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    overrides = {}
    if getattr(args, "storage", None):
        overrides["vector_storage"] = args.storage
    if getattr(args, "colbert_pool", None) is not None:
        overrides["colbert_pool"] = args.colbert_pool
    if args.profile:
        overrides["performance_profile"] = args.profile
    if args.command in ("benchmark", "evaluate"):
        overrides["workload"] = "evaluation"
    elif args.command in ("ingest", "index"):
        overrides.update(workload="index", embed_fp16=False, cold_vectors=False)
    if args.provider:
        overrides["llm_provider"] = args.provider
    elif args.command == "index" or args.offline:
        overrides["llm_provider"] = "qwen"
    if args.offline:
        overrides["offline"] = True
    cfg = Settings(**overrides)
    if args.command == "benchmark" and (
        args.cold_vectors or cfg.performance_profile == "benchmark"
    ):
        cfg.cold_vectors = True
    logging.basicConfig(format="%(message)s", level=logging.WARNING)
    logging.getLogger("hp_rag").setLevel(logging.INFO)
    cfg.root.mkdir(parents=True, exist_ok=True)
    folder = cfg.root / "corpus"
    cmd = args.command
    if cmd in ("storage", "maintain"):
        from .maintenance import maintain, usage

        print(
            json.dumps(
                usage(cfg) if cmd == "storage" else maintain(cfg, args.kind, args.apply), indent=2
            )
        )
        return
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
        from .performance import lease

        with lease(cfg):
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
    if cmd == "migrate":
        from .migration import migrate
        from .performance import lease

        cfg.workload = "index"
        try:
            with lease(cfg):
                report = inspect(client, store, name, version, chapters)
                print(
                    json.dumps(
                        migrate(
                            client, cfg, name, args.variant, report["points"], apply=args.apply
                        ),
                        indent=2,
                    )
                )
        finally:
            client.close()
            store.db.close()
        return
    import sys

    from .runtime import execute

    callback = None
    if getattr(args, "stream_draft", False):
        print("Unverified draft stream (final verified JSON on stdout)", file=sys.stderr)

        def callback(piece):
            print(piece, end="", file=sys.stderr, flush=True)

    llm = Providers(cfg, callback)
    try:
        if cmd == "benchmark":
            from .benchmark import compare

            compare(args, cfg, version, chapters, name, client, store)
            return
        if cmd == "index":
            from .indexes import leaves, publish

            rows = leaves(client, name, chapters, version, cfg.index_sample)
            for kind in ("raptor", "graph") if args.kind == "both" else [args.kind]:
                print(json.dumps(publish(cfg, llm, BGE(cfg), kind, name, rows)), flush=True)
            return
        execute(args, cfg, version, chapters, name, client, store, BGE(cfg), llm, CrossEncoder(cfg))
    finally:
        llm.close()
        client.close()
        store.db.close()


if __name__ == "__main__":
    main()
