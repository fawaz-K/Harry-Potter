"""Recursive, bounded cosine clusters over the published BGE space."""

import base64
from collections import defaultdict
from itertools import zip_longest

import numpy as np

from .config import digest
from .gemini import prompt
from .indexes import SUMMARY, allowed
from .providers import task

PROMPT = "raptor-1"


def clusters(current, job):
    cfg = job.cfg
    keys = list(current)
    vectors = np.array([current[k]["vector"] for k in keys], dtype=np.float32)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
    pending = np.ones(len(keys), dtype=bool)
    model = task(job.llm, "raptor")
    for i, key in enumerate(keys):
        if not pending[i]:
            continue
        pending[i] = False
        group = [i]
        while len(group) < cfg.cluster_size and pending.any():
            center = vectors[i] if cfg.cluster_method == "seed" else vectors[group].mean(axis=0)
            scores = vectors @ center / max(np.linalg.norm(center), 1e-8)
            scores[~pending] = -np.inf
            j = int(scores.argmax())
            if scores[j] < cfg.cluster_threshold:
                break
            data = [current[keys[k]]["data"] for k in group + [j]]
            if model.count(prompt(SUMMARY, data)) + cfg.summary_tokens > cfg.context_window:
                break
            pending[j] = False
            group.append(j)
        yield [keys[j] for j in group]


def build(job, rows):
    current = {key: dict(refs=[key], vector=v, data=job.source(c)) for key, (c, v) in rows.items()}
    nodes = {}
    for level in range(1, job.cfg.tree_depth + 1):
        if len(current) <= job.cfg.tree_stop:
            break
        next_level = {}
        new = []
        for keys in clusters(current, job):
            if len(keys) == 1:
                next_level[keys[0]] = current[keys[0]]
                continue
            summary = job.summary("raptor", [current[k]["data"] for k in keys])
            ident = digest([job.namespace, level, keys, summary])
            refs = sorted({r for k in keys for r in current[k]["refs"]})
            node = dict(children=keys, refs=refs, summary=summary, level=level)
            nodes[ident] = node
            new.append(node)
            next_level[ident] = node
        if not new:
            break
        job.embed(new)
        current = {k: dict(v, data=v.get("summary", v.get("data"))) for k, v in next_level.items()}
    if not nodes:
        raise ValueError("No RAPTOR clusters fit. Check threshold, budget and sample size.")
    return dict(
        nodes=nodes,
        roots=list(current),
        dense={
            k: base64.b64encode(v.astype("<f4").tobytes()).decode("ascii")
            for k, (_, v) in rows.items()
        },
    )


def prepare(index):
    index["_matrix"] = np.asarray([n["vector"] for n in index["nodes"].values()], dtype=np.float64)
    # Replace Python float lists with views into the same scoring matrix.
    for node, row in zip(index["nodes"].values(), index["_matrix"], strict=True):
        node["vector"] = row


def search(index, q, vector, cfg):
    def similarity(key):
        dense = index["dense"][key]
        if isinstance(dense, str):
            dense = np.frombuffer(base64.b64decode(dense), dtype="<f4")
            index["dense"][key] = dense
        return float(vector @ dense)

    levels = defaultdict(list)
    if "_matrix" not in index:
        prepare(index)
    if not index["nodes"]:
        return []
    scores = index["_matrix"] @ vector
    for (nid, node), score in zip(index["nodes"].items(), scores, strict=True):
        level = node["level"] if cfg.tree_search == "per_level" else 0
        refs = [r for r in node["refs"] if allowed(index["leaves"][r], q.filters)]
        if refs:
            levels[level].append((float(score), nid, refs))
    order = [sorted(v, reverse=True)[: cfg.auxiliary_k] for v in levels.values()]
    groups = []
    for batch in zip_longest(*order):
        for row in batch:
            if row:
                _, nid, refs = row
                groups.append([(k, nid) for k in sorted(refs, key=similarity, reverse=True)])
    return [pair for batch in zip_longest(*groups) for pair in batch if pair]
