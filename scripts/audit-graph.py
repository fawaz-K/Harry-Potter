"""Small, independently labeled passage check. Reads a published graph only."""

import json
from pathlib import Path

from hp_rag.config import Settings
from hp_rag.graph import norm
from hp_rag.indexes import read
from hp_rag.ingest import load
from hp_rag.providers import Providers
from hp_rag.storage import build_id


def compare(actual, expected):
    return dict(
        matches=len(actual & expected),
        returned=len(actual),
        labeled=len(expected),
        precision=len(actual & expected) / max(1, len(actual)),
        recall=len(actual & expected) / len(expected),
    )


def edge(a, kind, b):
    left, right = norm(a), norm(b)
    if kind == "family":
        left, right = sorted((left, right))
    return left, kind, right


def audit(index, gold):
    (ref,) = [
        key
        for key, c in index["leaves"].items()
        if all(c[k] == gold[k] for k in ("source_id", "start", "end"))
    ]
    nodes = index["entities"]
    actual = {(norm(n["names"][0]), n["kind"]) for n in nodes.values() if ref in n["mentions"]}
    links = {
        edge(nodes[e["a"]]["names"][0], e["relation"], nodes[e["b"]]["names"][0])
        for e in index["edges"].values()
        if e["ref"] == ref
    }
    return dict(
        entities=compare(actual, {(norm(n), k) for n, k in gold["entities"]}),
        relationships=compare(links, {edge(*r) for r in gold["relationships"]}),
    )


if __name__ == "__main__":
    cfg = Settings(llm_provider="qwen", offline=True)
    version, _ = load(cfg.root / "corpus/manifest.json")
    llm = Providers(cfg)
    try:
        graph = read(cfg, llm, "graph", build_id(cfg, version))
        print(
            json.dumps(
                audit(graph, json.loads(Path("evaluation/opening.json").read_text(encoding="utf8")))
            )
        )
    finally:
        llm.close()
