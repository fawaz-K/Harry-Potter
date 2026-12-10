"""Opt-in navigation only. Both structures resolve to original child payloads."""

import json
import math
import re
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from .config import digest


class Summary(BaseModel):
    summary: str = Field(min_length=1, max_length=1800)


class Entity(BaseModel):
    name: str = Field(min_length=1)
    kind: Literal["character", "place", "spell", "object", "event"]

    def key(self):
        return self.kind + ":" + " ".join(self.name.casefold().split())


class Edge(BaseModel):
    subject: Entity
    predicate: str = Field(min_length=1)
    object: Entity
    quote: str = Field(min_length=1)
    timing: str
    uncertain: bool


class Relations(BaseModel):
    edges: list[Edge]


class Confirm(BaseModel):
    supported: bool


def graph(leaves, llm):
    result = []
    for leaf in leaves:
        text = leaf["original_text"]
        edges = llm.ask(
            "Extract typed relationships directly supported by this text. Provide the shortest exact quote containing both literal entity names. Include narrative timing, label uncertainty. Do not merge aliases or infer from outside knowledge.",
            text,
            Relations,
            limit=4096,
        )
        for e in edges.edges:
            if e.quote not in text or not all(
                x.name.casefold() in e.quote.casefold() for x in (e.subject, e.object)
            ):
                continue
            if not llm.ask(
                "Does the literal quote alone support the proposed relationship? Reject ambiguous referents.",
                e.model_dump(),
                Confirm,
            ).supported:
                continue
            pos = leaf["start"] + text.index(e.quote)
            result.append(
                dict(
                    a=e.subject.key(),
                    b=e.object.key(),
                    relation=e.predicate,
                    timing=e.timing,
                    uncertain=e.uncertain,
                    start=pos,
                    end=pos + len(e.quote),
                    **{k: leaf[k] for k in ("child_id", "source_id", "book_id", "chapter_number")},
                )
            )
    return result


def raptor(leaves, model, llm, cfg):
    from sklearn.cluster import KMeans

    nodes = {}
    for leaf in leaves:
        cid = leaf["child_id"]
        nodes[cid] = dict(id=cid, level=0, children=[], leaves=[cid], text=leaf["original_text"])
    current = list(nodes.values())
    for level in range(cfg.depth + 1):
        for i in range(0, len(current), cfg.batch):
            batch = current[i : i + cfg.batch]
            for node, v in zip(batch, model.encode([n["text"] for n in batch]), strict=True):
                node["vector"] = v.dense.tolist()
        if level == cfg.depth or len(current) <= 1:
            break
        labels = KMeans(
            n_clusters=math.ceil(len(current) / cfg.cluster_size), random_state=cfg.seed, n_init=5
        ).fit_predict(np.array([n["vector"] for n in current], dtype=np.float32))
        nxt = []
        for label in sorted(set(labels)):
            group = sorted(
                [n for n, cluster in zip(current, labels) if cluster == label],
                key=lambda n: n["id"],
            )
            for i in range(0, len(group), cfg.cluster_size):
                subset = group[i : i + cfg.cluster_size]
                summary = llm.ask(
                    "Summarize narrative developments and themes supported only by the passages. Do not speculate.",
                    [n["text"] for n in subset],
                    Summary,
                    flash=True,
                )
                ids = [n["id"] for n in subset]
                node = dict(
                    id=digest(ids),
                    text=summary.summary,
                    level=level + 1,
                    children=ids,
                    leaves=[x for n in subset for x in n["leaves"]],
                )
                nxt.append(node)
        if len(nxt) >= len(current):
            break
        nodes.update({n["id"]: n for n in nxt})
        current = nxt
    for node in nodes.values():
        if not node["level"]:
            node.pop("text")
    return list(nodes.values())


def build(kind, name, client, store, model, llm, cfg):
    leaves = []
    cursor = None
    while True:
        page, cursor = client.scroll(
            name, offset=cursor, limit=128, with_payload=True, with_vectors=False
        )
        leaves.extend(p.payload for p in page)
        if not cursor:
            break
    data = graph(leaves, llm) if kind == "graph" else raptor(leaves, model, llm, cfg)
    with store.db:
        store.db.execute(
            "INSERT OR REPLACE INTO knowledge VALUES(?,?,?)", (name, kind, json.dumps(data))
        )
    return len(data)


def eligible(p, scope):
    return (not scope.book_ids or p["book_id"] in scope.book_ids) and (
        not scope.chapter_numbers or p["chapter_number"] in scope.chapter_numbers
    )


def traverse(edges, q, depth):
    edges = [e for e in edges if not e["uncertain"] and eligible(e, q.filters)]
    frontier = {
        x
        for e in edges
        for x in (e["a"], e["b"])
        if re.search(r"(?<!\w)" + re.escape(x.split(":", 1)[1]) + r"(?!\w)", q.query.casefold())
    }
    hits = []
    for _ in range(depth):
        touching = [e for e in edges if {e["a"], e["b"]} & frontier]
        hits.extend(e["child_id"] for e in touching)
        frontier = {x for e in touching for x in (e["a"], e["b"])} - frontier
    return list(dict.fromkeys(hits))


def augment(kind, name, store, client, model, queries, candidates, cfg):
    row = store.db.execute(
        "SELECT body FROM knowledge WHERE build=? AND kind=?", (name, kind)
    ).fetchone()
    if not row:
        raise ValueError(f"Build {kind} for this experiment first")
    data = json.loads(row[0])
    for q in queries:
        if kind == "graph":
            ids = traverse(data, q, cfg.graph_depth)
        else:
            v = model.encode([q.query])[0].dense

            def score(n):
                return float(v @ np.asarray(n["vector"]))

            summaries = sorted((n for n in data if n["level"]), key=score, reverse=True)[:3]
            allowed = {cid for node in summaries for cid in node["leaves"]}
            ids = [
                n["id"]
                for n in sorted((n for n in data if n["id"] in allowed), key=score, reverse=True)
            ]
        count = 0
        for i in range(0, len(ids), 32):
            lookup = {
                str(p.id): p.payload
                for p in client.retrieve(
                    name, ids[i : i + 32], with_payload=True, with_vectors=False
                )
            }
            for cid in ids[i : i + 32]:
                if cid not in lookup or not eligible(lookup[cid], q.filters):
                    continue
                item = candidates.setdefault(cid, dict(child=lookup[cid], matches={}))
                item["matches"].setdefault(q.query_id, dict(rank=31 + count, rrf=None))[kind] = True
                count += 1
                if count >= 10:
                    break
            if count >= 10:
                break
