"""Independent native prefetches. Never compare RRF across separate questions."""

import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from time import perf_counter

from qdrant_client import models as m

from .performance import add, record, timed
from .query import role_score
from .tracing import current, passages, stage

BRANCHES = ("dense", "sparse", "colbert")


def lexical_ids(db, q):
    words = re.findall(r"[^\W\d_]+", q.query.lower())
    stop = set(
        "what why when where are which how who was were did does the his her their them they that this with from about and book books chapter chapters tell would could should have had has him for she into opening openings start beginning during before after".split()
    )
    terms = list(dict.fromkeys(w for w in words if len(w) > 2 and w not in stop))[:24]
    scope = ""
    params = []
    for column, values in [("book", q.filters.book_ids), ("chapter", q.filters.chapter_numbers)]:
        if values:
            scope += f" AND {column} IN ({','.join('?' for _ in values)})"
            params.extend(values)
    ids = []
    if q.filters.book_ids and set(words) & {"opening", "openings", "beginning", "start"}:
        ids.extend(
            r[0]
            for r in db.execute(
                "SELECT id FROM passages WHERE 1" + scope + " ORDER BY chapter,pos LIMIT 3", params
            )
        )
    if terms:
        expr = " OR ".join(f'"{t}"' for t in terms)
        ids.extend(
            r[0]
            for r in db.execute(
                "SELECT id FROM passages WHERE passages MATCH ?" + scope + " ORDER BY rank LIMIT 8",
                [expr, *params],
            )
        )
    # Death scenes often describe the event without using the question's verb.
    # Add a focused lexical branch for named subjects in outcome questions.
    if re.search(r"\b(?:die|died|death|killed)\b", q.query, re.I):
        names = [
            w for w in re.findall(r"\b[A-Z][a-z]{2,}\b", q.query)
            if w not in {"How", "Who", "What", "When", "Why", "Where"}
        ]
        if names:
            expr = (
                f'"{names[0]}" AND ("died" OR "death" OR "dead" OR "killed" OR "die" '
                'OR "fell" OR "falling" OR "struck" OR "curse" OR "hit")'
            )
            focused = [
                r[0] for r in db.execute(
                    "SELECT id FROM passages WHERE passages MATCH ?" + scope + " ORDER BY rank LIMIT 12",
                    [expr, *params],
                )
            ]
            ids = focused + ids
    return list(dict.fromkeys(ids))


def supplement(client, name, queries, results, path):
    if not path.is_file():
        return
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        lists = {q.query_id: lexical_ids(db, q) for q in queries}
    ids = list(dict.fromkeys(i for matches in lists.values() for i in matches))
    if not ids:
        return
    points = {
        str(p.id): p.payload
        for p in client.retrieve(name, ids=ids, with_payload=True, with_vectors=False)
    }
    for q in queries:
        for rank, key in enumerate(lists[q.query_id], 1):
            c = points.get(key)
            if (
                not c
                or (q.filters.book_ids and c["book_id"] not in q.filters.book_ids)
                or (
                    q.filters.chapter_numbers
                    and c["chapter_number"] not in q.filters.chapter_numbers
                )
            ):
                continue
            item = results.setdefault(c["child_id"], dict(child=c, matches={}))
            match = item["matches"].setdefault(q.query_id, dict(rank=30 + rank))
            match["lexical"] = rank
        # Interleave the best lexical hits with the existing fused ranking.
        matches = [r["matches"][q.query_id] for r in results.values() if q.query_id in r["matches"]]
        for rank, mch in enumerate(
            sorted(matches, key=lambda x: min(x["rank"], x.get("lexical", 100) * 3)), 1
        ):
            mch["rank"] = rank


def search(client, name, q, v, *, colbert_pool=0, use_colbert=True):
    start = perf_counter()
    f = q.filters.qdrant()
    named = v.named()
    params = {"dense": m.SearchParams(hnsw_ef=100), "colbert": m.SearchParams(exact=True)}
    limit = colbert_pool or 50
    pre = [
        m.Prefetch(query=named[k], using=k, filter=f, params=params.get(k), limit=limit)
        for k in (BRANCHES[:2] if colbert_pool or not use_colbert else BRANCHES)
    ]
    fusion = m.RrfQuery(rrf=m.Rrf(k=61))
    if colbert_pool and use_colbert:
        # Only score token vectors for the filtered RRF shortlist.
        pre = [m.Prefetch(prefetch=pre, query=fusion, limit=colbert_pool, filter=f)]
    points = client.query_points(
        collection_name=name,
        prefetch=pre,
        query=named["colbert"] if colbert_pool and use_colbert else fusion,
        **(
            dict(using="colbert", search_params=params["colbert"], query_filter=f)
            if colbert_pool and use_colbert
            else {}
        ),
        limit=30,
        with_payload=True,
        with_vectors=False,
    ).points
    return points, perf_counter() - start


def retrieve(
    client, name, queries, model, concurrency=4, *, auxiliary=None, question="", colbert_pool=0,
    use_colbert=True
):
    record(vector_collection=name, colbert_pool=colbert_pool)
    with stage("encode", queries=len(queries), model="BGE-M3"):
        texts = [q.query for q in queries]
        vectors = (model.encode_query(texts, colbert=use_colbert)
                   if hasattr(model, "encode_query") else model.encode(texts))
    cfg = getattr(model, "cfg", None)
    if cfg and getattr(cfg, "release_models", False) and cfg.gpu_policy == "exclusive":
        # Qdrant and lazy tree/graph loading can now use the encoder's memory.
        from .models import release

        release(model)
    results = {}
    timings = {}
    trace = current.get()

    def run(q, vector):
        # Pool threads do not inherit context variables. Capture the request here
        # and keep the hybrid stage open until all native queries have joined.
        if trace:
            trace.event("hybrid", "query_started", "running", dict(query=q.query_id))
        points, seconds = search(client, name, q, vector, colbert_pool=colbert_pool,
                                 use_colbert=use_colbert)
        if trace:
            trace.event(
                "hybrid",
                "query_results",
                "running",
                dict(query=q.query_id, fused_count=len(points)),
                seconds,
            )
        return points, seconds

    with (
        ThreadPoolExecutor(max_workers=concurrency) as pool,
        stage(
            "hybrid",
            prefetch_limit=colbert_pool or 50,
            fusion_limit=colbert_pool or 30,
            rrf_k=61,
        representations=list(BRANCHES if use_colbert else BRANCHES[:2]),
            colbert_pool=colbert_pool,
            final_limit=30,
        ) as info,
    ):
        jobs = [pool.submit(run, q, v) for q, v in zip(queries, vectors, strict=True)]
        lookups = {}
        if auxiliary and getattr(getattr(auxiliary, "cfg", None), "parallel_search", False):
            from contextvars import copy_context

            for q, v in zip(queries, vectors, strict=True):
                for kind in auxiliary.routes(q, question)[1:]:
                    lookups[q.query_id, kind] = pool.submit(
                        copy_context().run, auxiliary.lookup, kind, q, v.dense
                    )
        for q, job in zip(queries, jobs):
            hits, timings[q.query_id] = job.result()
            add("native_query_s", timings[q.query_id])
            for rank, hit in enumerate(hits, 1):
                item = results.setdefault(
                    hit.payload["child_id"], dict(child=hit.payload, matches={})
                )
                item["matches"][q.query_id] = {
                    "rank": rank,
                    "maxsim" if colbert_pool else "rrf": float(hit.score),
                }
        if trace:
            info.update(
                candidates=passages(results), unique_passages=len(results), query_seconds=timings
            )
    if auxiliary:
        for q, v in zip(queries, vectors, strict=True):
            if lookups:
                auxiliary.fuse(results, q, v.dense, question, lookups)
            else:
                auxiliary.fuse(results, q, v.dense, question)
    if hasattr(model, "cfg") and getattr(model.cfg, "root", None):
        supplement(client, name, queries, results, model.cfg.root / (name + ".fts"))
    return results, timings


def rerank(candidates, queries, encoder, k=5, *, cfg=None, full=False, diverse=False, focus=""):
    rows = [
        (q, cid, item["child"]["original_text"])
        for q in queries
        for cid, item in candidates.items()
        if q.query_id in item["matches"]
    ]
    add("pairs_available", len(rows))
    scores = []
    progressive = (
        cfg
        and cfg.adaptive
        and not full
        and len(queries) == 1
        and len(queries[0].filters.book_ids) <= 1
    )
    if progressive:
        from .routing import BROAD, LINKS

        q = queries[0]
        progressive = not BROAD.search(q.query)
    if progressive:

        def match(row):
            return candidates[row[1]]["matches"][q.query_id]

        rows.sort(key=lambda row: match(row)["rank"])
        first = {}
        for row in rows:
            for branch, rank in match(row).get("ranks", {"hybrid": match(row)["rank"]}).items():
                if branch not in first or rank < first[branch][0]:
                    first[branch] = (rank, row[1])
        reserved = {cid for _, cid in first.values()}
        rows.sort(key=lambda row: row[1] not in reserved)
        initial = cfg.candidate_limit or (
            20 if LINKS.search(q.query) else 10 if cfg.performance_profile == "fast" else 15
        )
        limits = sorted({initial, max(initial, 15), max(initial, 20), len(rows)})
    else:
        limits = [len(rows)]
    confident = False
    for limit in limits:
        batch = rows[len(scores) : limit]
        if not batch:
            break
        with timed("score_s"):
            scores.extend(encoder.scores([[query.query, p] for query, _, p in batch]))
        if progressive:
            ordered = sorted(scores, reverse=True)
            confident = (
                len(scores) >= max(k, 2)
                and ordered[0] >= cfg.confidence_floor
                and ordered[0] - ordered[1] >= cfg.confidence_gap
            )
            if confident:
                break
    record(confident=confident)
    add("pairs_scored", len(scores))
    rows = rows[: len(scores)]
    selected = {}
    for (q, cid, _), s in zip(rows, scores, strict=True):
        candidates[cid]["matches"][q.query_id]["score"] = float(s)
    for q in queries:
        ids = [cid for query, cid, _ in rows if query.query_id == q.query_id]
        ids.sort(key=lambda cid: -candidates[cid]["matches"][q.query_id]["score"])
        if diverse and not q.filters.book_ids and ids:
            # Retain the two strongest hits and prefer relevant evidence from other volumes.
            keep = ids[:2]
            seen = {candidates[cid]["child"]["book_id"] for cid in keep}
            best_score = candidates[ids[0]]["matches"][q.query_id]["score"]
            for cid in ids[2:]:
                book = candidates[cid]["child"]["book_id"]
                if (
                    book not in seen
                    and candidates[cid]["matches"][q.query_id]["score"] >= best_score * 0.5
                ):
                    seen.add(book)
                    keep.append(cid)
            ids = keep + [cid for cid in ids if cid not in keep]
        if focus and k >= 3:
            # Reserve up to two distinct biographical anchors within this query's scope.
            roles = {
                cid: role_score(focus, candidates[cid]["child"]["original_text"]) for cid in ids
            }
            priority = sorted((cid for cid in ids if roles[cid] >= 3), key=lambda cid: -roles[cid])[
                :2
            ]
            ids = priority + [cid for cid in ids if cid not in priority]
        lexical = [
            cid for cid in ids if candidates[cid]["matches"][q.query_id].get("lexical", 100) <= 2
        ]
        if lexical and k >= 4:
            lexical.sort(key=lambda cid: candidates[cid]["matches"][q.query_id]["lexical"])
            top = ids[:2] + lexical
            ids = list(dict.fromkeys(top + ids))
        if diverse and len(queries) > 1 and k >= 3:
            from .facets import prioritize

            ids = prioritize(ids, candidates, q, focus)
        if len(q.filters.book_ids) > 1 and len(q.filters.book_ids) <= k:
            # Reserve the best available hit per requested book, then fill
            # remaining places by score. Preserve score order within the result.
            best = {}
            for cid in ids:
                best.setdefault(candidates[cid]["child"]["book_id"], cid)
            keep = set(best.values())
            for cid in ids:
                if len(keep) >= k:
                    break
                keep.add(cid)
            ids = [cid for cid in ids if cid in keep]
        for rank, cid in enumerate(ids[:k], 1):
            item = candidates[cid]
            match = item["matches"][q.query_id]
            match["rerank"] = rank
            selected.setdefault(cid, dict(child=item["child"], matches={}))["matches"][
                q.query_id
            ] = match
    return selected
