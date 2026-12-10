# Knowledge extensions

Use opt-in, per-build SQLite records so these additional evidence sources never alter the baseline collections. The original parent and child IDs remain the join keys.

RAPTOR starts from every indexed child’s BGE dense vector. At each level use seeded KMeans with ceil(n / cluster_size) groups, then split oversized groups in sorted ID order. Stop at a single root, no progress or the depth limit. Flash summarizes each group using only its input passages. Each summary stores depth, children, leaf lineage and a BGE embedding. Search by cosine and follow the best matching summaries back to eligible original leaves. Default group cap 8, depth 4, seed 42.

Graph extraction uses Flash-Lite on original children. Request typed subject, predicate, typed object, literal support, timing and uncertainty. Only merge case and whitespace variants of a name within the same type. Explicit aliases can be separate edges. Require both names in a literal source quote and reject unsupported relationships through a second check. Store absolute support offsets, uncertainty, book and chapter scope and leaf IDs. Traverse matching entities bidirectionally for at most two hops. Exclude uncertain edges from factual traversal.

Routing is opt-in and additive. The core always performs its three independent searches. Knowledge navigation contributes eligible source candidates to the same per-query reranker. Summaries and edges cannot be cited. Measure these runs separately from A through D.
