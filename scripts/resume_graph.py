"""Continue GraphRAG using the verified corpus export in a full RAPTOR snapshot."""

import json
import logging
import time

import index_local  # noqa: F401 – use the same offline environment as the original build

from hp_rag.config import Settings
from hp_rag.indexes import publish, read
from hp_rag.ingest import load
from hp_rag.models import BGE
from hp_rag.providers import LocalError, Providers
from hp_rag.storage import _check_record, build_id


def run_once():
    logging.basicConfig(format="%(message)s", level=logging.WARNING)
    logging.getLogger("hp_rag").setLevel(logging.INFO)
    cfg = Settings(workload="index", embed_fp16=False)
    version, chapters = load(cfg.root / "corpus/manifest.json")
    name = build_id(cfg, version)
    sources = {c.source_id: c for c in chapters}
    llm = Providers(cfg)
    try:
        leaves = read(cfg, llm, "raptor", name)["leaves"]
        if {c["source_id"] for c in leaves.values()} != sources.keys():
            raise ValueError("Incomplete RAPTOR export")
        for child in leaves.values():
            _check_record(child, sources[child["source_id"]], version)
        # Graph extraction reads only original text. It never consumes tree summaries.
        rows = {key: (child, None) for key, child in leaves.items()}
        print(json.dumps(publish(cfg, llm, BGE(cfg), "graph", name, rows)), flush=True)
    finally:
        llm.close()


def main():
    # A model eviction can race the final Ollama placement check. Reopen
    # providers and replay committed work only for transient local failures.
    for attempt in range(5):
        try:
            return run_once()
        except LocalError as exc:
            if attempt == 4 or not str(exc).startswith(
                (
                    "Ollama chat failed",
                    "Ollama ps failed",
                    "Ollama tags failed",
                    "Model placement unavailable",
                )
            ):
                raise
            delay = 15 * 2**attempt
            logging.warning(
                "Local inference interrupted. Reopening checkpoints in %d seconds (retry %d/4)",
                delay,
                attempt + 1,
            )
            time.sleep(delay)


if __name__ == "__main__":
    main()
