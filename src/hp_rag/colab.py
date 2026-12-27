"""Prepare evidence locally. Never start generation or contact a notebook."""

from contextlib import closing

from qdrant_client import QdrantClient

from .ingest import load
from .migration import search_collection
from .models import BGE, CrossEncoder, release
from .performance import lease
from .providers import Providers
from .query import Query, Scope, explicit
from .retrieval import rerank, retrieve
from .routing import Auxiliary, strategies
from .storage import build_id
from .tracing import current, passages, stage


def _ranked(selected, queries):
    seen = set()
    for rank in range(1, 9):
        for q in queries:
            for item in selected.values():
                if item["matches"].get(q.query_id, {}).get("rerank") != rank:
                    continue
                c = item["child"]
                key = c["source_id"], c["start"], c["end"]
                if key in seen:
                    continue
                seen.add(key)
                yield dict(
                    book_id=c["book_id"],
                    chapter_number=c["chapter_number"],
                    source_id=key[0],
                    start=key[1],
                    end=key[2],
                    text=c["original_text"],
                )
                if len(seen) == 8:
                    return


def _search(cfg, name, queries, question):
    trace = current.get()
    routes = set(strategies(cfg, question))
    with (
        closing(QdrantClient(url=cfg.qdrant_url, timeout=cfg.timeout)) as client,
        closing(Providers(cfg)) as providers,
    ):
        collection = search_collection(client, cfg, name)
        aux = None
        if routes - {"hybrid"}:
            aux = Auxiliary(cfg, providers, name)
            missing = [kind for kind, key in aux.indexes.ids.items() if not key]
            if missing and cfg.strategy == "enabled":
                raise ValueError(f"No compatible {missing[0]} index.")
            if missing:
                aux.cfg = cfg.model_copy(update={kind + "_enabled": False for kind in missing})
                routes.difference_update(missing)
        if trace:
            trace.strategies.update(routes)
        with stage("retrieve", routes=sorted(routes)):
            candidates, _ = retrieve(
                client,
                collection,
                queries,
                BGE(cfg),
                auxiliary=aux,
                question=question,
                colbert_pool=cfg.colbert_pool,
            )
    if trace:
        trace.passages = len(candidates)
    with stage("rerank", before=len(candidates)) as info:
        ranker = CrossEncoder(cfg)
        try:
            selected = rerank(
                candidates, queries, ranker, k=8, full=True, diverse=len(queries) > 1, cfg=cfg
            )
        finally:
            release(ranker)
        if trace:
            info.update(after=len(selected), candidates=passages(selected))
    return list(_ranked(selected, queries))


def prepare(cfg, question, *, parts=None, book=None, infer_scope=True):
    if not cfg.offline:
        raise ValueError("Colab retrieval requires offline settings")
    with lease(cfg):
        version, chapters = load(cfg.root / "corpus/manifest.json")
        name = build_id(cfg, version)
        if trace := current.get():
            trace.stop("question", index=name)
        with stage("analyze", method="Explicit book and chapter filters"):
            books, numbers = explicit(question, chapters) if infer_scope else (set(), set())
            scope = Scope(
                book_ids=[book] if book else sorted(books), chapter_numbers=sorted(numbers)
            )
            queries = [
                Query(
                    query_id=str(i),
                    query=text,
                    filters=scope,
                    route="filtered" if scope.book_ids or numbers else "global",
                )
                for i, text in enumerate(parts or [question])
            ]
        # Direct offsets are more reliable than similarity for an explicit opening.
        openings = infer_scope and books and not numbers and "opening settings" in question.lower()
        with stage("route") as info:
            info.update(
                mode="chapter openings" if openings else cfg.strategy, filters=scope.model_dump()
            )
        if openings:
            with stage("retrieve"):
                rows = [
                    dict(
                        book_id=c.book_id,
                        chapter_number=1,
                        source_id=c.source_id,
                        start=0,
                        end=min(len(c.text), 2700),
                        text=c.text[:2700],
                    )
                    for c in chapters
                    if c.book_id in books and c.chapter_number == 1
                ]
                if len(rows) != len(books):
                    raise ValueError("Missing book opening")
                if trace:
                    trace.passages = len(rows)
        else:
            rows = _search(cfg, name, queries, question)
        with stage("optimize") as info:
            if not rows:
                raise ValueError("No passages retrieved")
            info.update(passages=rows)
        return [
            dict(
                id=f"E{i}",
                source=row["source_id"],
                start=row["start"],
                end=row["end"],
                text=row["text"],
            )
            for i, row in enumerate(rows, 1)
        ]
