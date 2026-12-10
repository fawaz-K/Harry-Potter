"""Independent native prefetches. Never compare RRF across separate questions."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from qdrant_client import models as m

from .chunking import passage

BRANCHES = ("dense", "sparse", "colbert")


def search(client, name, q, v, branches=BRANCHES):
    start = perf_counter()
    f = q.filters.qdrant()
    named = v.named()
    params = {"dense": m.SearchParams(hnsw_ef=100), "colbert": m.SearchParams(exact=True)}
    pre = [
        m.Prefetch(query=named[k], using=k, filter=f, params=params.get(k), limit=50)
        for k in branches
    ]
    points = client.query_points(
        collection_name=name,
        prefetch=pre,
        query=m.RrfQuery(rrf=m.Rrf(k=61)),
        limit=30,
        with_payload=True,
        with_vectors=False,
    ).points
    return points, perf_counter() - start


def retrieve(client, name, queries, model, concurrency=4, branches=BRANCHES):
    vectors = model.encode([q.query for q in queries])
    results = {}
    timings = {}
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        jobs = [
            pool.submit(search, client, name, q, v, branches)
            for q, v in zip(queries, vectors, strict=True)
        ]
        for q, job in zip(queries, jobs):
            hits, timings[q.query_id] = job.result()
            for rank, hit in enumerate(hits, 1):
                item = results.setdefault(
                    hit.payload["child_id"], dict(child=hit.payload, matches={})
                )
                item["matches"][q.query_id] = dict(rank=rank, rrf=float(hit.score))
    return results, timings


def rerank(candidates, queries, encoder, k=5):
    rows = [
        (q, cid, passage(item["child"]))
        for q in queries
        for cid, item in candidates.items()
        if q.query_id in item["matches"]
    ]
    scores = (
        encoder.scores([[q.query, p] for q, _, p in rows])
        if encoder
        else [-candidates[cid]["matches"][q.query_id]["rank"] for q, cid, _ in rows]
    )
    selected = {}
    for (q, cid, _), s in zip(rows, scores, strict=True):
        candidates[cid]["matches"][q.query_id]["score"] = float(s)
    for q in queries:
        ids = [cid for cid, item in candidates.items() if q.query_id in item["matches"]]
        ids.sort(key=lambda cid: -candidates[cid]["matches"][q.query_id]["score"])
        for rank, cid in enumerate(ids[:k], 1):
            item = candidates[cid]
            match = item["matches"][q.query_id]
            match["rerank"] = rank
            selected.setdefault(cid, dict(child=item["child"], matches={}))["matches"][
                q.query_id
            ] = match
    return selected
