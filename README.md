# Harry Potter Advanced RAG Assistant

Python 3.12 CLI for a private, edition-specific seven-book corpus. See [verification and measured results](docs/results.md), [knowledge structures](docs/knowledge.md) and the [master specification](Harry_Potter_RAG_Implementation_Prompt.md).

## This workspace

The combined PDF has already been prepared in `data/corpus`. The seven text files, manifest, models, databases and run outputs stay local and are excluded from Git. The local build uses the official Windows Qdrant 1.17.0 executable, with the private database under `.runtime/local`. Check progress without starting another writer.

```powershell
.\.venv\Scripts\hp.exe status --experiment A
.\.venv\Scripts\hp.exe validate
```

After completion use `hp inspect --experiment A`. If the computer was restarted, run `.\scripts\start-local.ps1` and repeat the ingestion command to resume. The script requires the verified native binary in this workspace. A new Docker volume will not contain the native server's indexes. Keep the server, corpus, cache and SQLite files together when backing up.

### GPU indexing in this workspace

The local A/B queue uses `.venv-gpu` with PyTorch 2.8.0+cu128 and `cuda:0`. To resume **only after the previous queue has stopped**, start the same Qdrant server and run the following from the project root.

```powershell
.\scripts\finish-local.ps1 -Device cuda:0
```

This runs ingestion, verification and development benchmarks for A then B without Gemini. The original CPU environment remains available with `-Device cpu`. Both use the same model revision, FP32, batch size 8, cache, chapter checkpoints and Qdrant collection IDs. Never run both writers at once. The device setting is local to the queue. The separate chat and preview commands keep their existing settings.

To reproduce the GPU environment on this Windows machine, use these commands only when setting up a new environment.

```powershell
uv venv --python .venv/Scripts/python.exe .venv-gpu
uv pip install --python .venv-gpu/Scripts/python.exe "torch==2.8.0+cu128" --index-url https://download.pytorch.org/whl/cu128 --no-deps
uv pip install --python .venv-gpu/Scripts/python.exe -c requirements.lock -e ".[models,eval,test]" "torch==2.8.0+cu128"
uv pip check --python .venv-gpu/Scripts/python.exe
```

With pinned weights on disk and cached first-chapter vectors, `.\.venv-gpu\Scripts\python.exe scripts/check-cuda.py` compares a fresh batch to the cache and times three warm encoding calls. The benchmark uses a temporary directory and does not update the index. For the original handoff at book 3, chapter 14, the CPU had committed 1,430 children across 49 sections. The eight-passage test reserved 2,422 MiB at peak and took a median 0.80 seconds per warm batch on the RTX 4050. These figures exclude Qdrant uploads and disk writes.

## Fresh installation

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
uv pip install -e ".[models,eval,test]"
Copy-Item .env.example .env
docker compose up -d
hp --help
```

Alternatively use `python -m pip install -e ".[models,eval,test]"`. The Windows CPU environment used for verification is recorded in `requirements.lock`. Use `-c requirements.lock` on that platform for exact constraints. The base package and test extra suffice for offline tests without model weights. Both local models use full precision. On a fresh machine the models download at their pinned revisions on first use. This workspace also recognizes `.runtime/models/<repository basename>/<commit>`. Set `HF_HUB_OFFLINE=1` after download to enforce local loading.

Qdrant HTTP and gRPC bind to loopback ports 6333 and 6334. The Compose volume is persistent. Do not expose these unauthenticated ports. The two model weight files total about 4.54 GB. The supplied edition has 6,640 recursive children. Their estimated raw ColBERT storage is 9.19 GB for A, before index overhead, staging builds and the binary embedding cache. Reserve space for all four collections, sentence vectors and longer contextual inputs. Check disk before each full build. On this machine the 6 GB GPU cannot be assumed to hold both FP32 models and activations. CPU was tested. CUDA requires a compatible PyTorch installation and its own memory and latency test.

## Corpus and offsets

```powershell
hp prepare .\harrypotter.pdf
hp validate
```

`omnibus.py` is a private preprocessing adapter guarded by the supplied edition's SHA-256. The PDF stays unchanged. Book and chapter bookmarks define half-open page intervals. The parser skips covers, front matter, chapter headings and copyright leaves. It joins wrapped lines in a paragraph, preserves printed hyphens, uses left-margin continuation at page breaks and restores detached opening letters. Two notice openings have no drop cap. The epilogue has a title-only leaf and is stored as section 37 of book 7 under its actual label. The numbered chapter counts are 17, 18, 22, 37, 38, 30 and 36. Inspect typography-sensitive passages against the PDF before using them as gold evidence. No OCR or global punctuation rewrite is applied.

For another authorized UTF-8 TXT or EPUB edition, put a manifest in `ROOT/corpus/manifest.json` and the files beside it. The `books` array must contain IDs 1 through 7 in order. Each entry includes `book_id`, `title`, `edition`, relative `path`, `sha256` and the exact ordered `chapters` title list. Optional `heading` is a multiline regular expression with title in capture group 1, default `^## (.+)$`. Only explicitly confirmed full lines in `remove_lines` are dropped. EPUB reads the OPF spine in sequence. The adapter fails closed on unrecognized headings, missing sections or digest changes. Input normalization uses LF, NFC and trimming of outer chapter whitespace. All offsets count Unicode code points in each cleaned chapter, start inclusive and end exclusive. A changed edition needs a new evaluation set.

## LLM access

Live calls default to disabled. Use a Gemini Developer API project with billing disabled. Set `GEMINI_API_KEY` privately and set `GEMINI_ENABLED=true` only when ready. The SDK can check model availability and generation capability for your key. It cannot certify a project's billing tier. No alternate provider, paid fallback or web tool is configured.

[Google's pricing page](https://ai.google.dev/gemini-api/docs/pricing) lists `gemini-3.5-flash` and `gemini-3.1-flash-lite` with free-tier text service. Availability and quotas vary. Google's free tier may use submitted content to improve products. Confirm permission to send selected source passages, queries and history before enabling. This includes [token counting](https://ai.google.dev/gemini-api/docs/tokens). No full text is needed by external services for A or B indexing or the local benchmark.

Flash-Lite handles structured analysis, enrichment, conversation compression, graph extraction and initial assessment. Flash handles answers, support verification, RAPTOR summaries and evaluation. The official `google-genai` client uses `https://generativelanguage.googleapis.com`. Persistent SQLite caching keys include model, prompt, response schema, input and limits. Requests share a rolling minute throttle and a conservative UTC daily cap across local processes. Transient timeouts, rate limits and selected 5xx responses retry at most three times with exponential backoff and jitter. Daily exhaustion stops the operation. Resume with the same command after quota returns. At 100 requests/day thousands of enrichment requests will require many days. These defaults are local safety limits, not promised API quotas.

## Commands

```powershell
hp ingest --experiment A
hp ingest --experiment B
hp ingest --experiment C
hp ingest --experiment D
hp ingest --experiment all
hp status --experiment B
hp inspect --experiment D
hp query --experiment A --thread research "In book 2, what woke Vernon?"
hp chat --experiment A --thread research
hp new
hp reset research
hp raptor --experiment A
hp graph --experiment A
hp query --experiment A --extensions both "How does Harry's sense of belonging change?"
hp benchmark evaluation/edition.json --experiment A --split dev
hp evaluate evaluation/edition.json --experiment all --split dev
hp evaluate evaluation/edition.json --experiment A --diagnostic no-rerank
hp evaluate evaluation/edition.json --experiment A --extensions graph
```

Choose an individual ingest or `all`. Each chapter commits progress only after acknowledged upserts. An interrupted chapter can be replayed using cached descriptions and vectors. Do not launch two writers for the same build. The canonical names are Qdrant aliases pointing to independently versioned physical collections. Publication swaps one alias atomically only after source, count, dimensionality and parent checks. Old builds remain for rollback. `status` counts completed chapters, while `inspect` requires a published collection. Each query explicitly selects an experiment. `new` prints a new thread ID. `reset` deletes that thread's checkpoints. The separate LLM cache persists. Use `/quit` to end chat.

## Architecture and module contracts

```mermaid
flowchart TD
  PDF[Authorized PDF] --> TXT[Seven TXT files]
  TXT --> C[Verified chapters]
  EPUB[Authorized EPUB or TXT] --> C
  C --> Split[Recursive or semantic parents and children]
  Split --> P[(SQLite original parents)]
  Split --> E[Optional child description]
  E --> M[Local BGE-M3]
  M --> Q[(Qdrant A B C D)]
  U[Question and checkpoint history] --> A[Structured analysis and routing]
  A -->|No retrieval| F[Finish]
  A -->|In domain| R[Dense + sparse + exhaustive MaxSim]
  Q --> R
  R --> H[Per-query native RRF]
  H --> X[Per-query cross-encoder]
  K[Optional RAPTOR or graph leaf IDs] --> X
  X --> B[Merge, balance and budget original spans]
  P --> B
  B --> V[Assess evidence]
  V --> G[Generate and verify citations]
  V -->|Bounded correction| R
  G -->|Unsupported| R
  G --> F
  F --> T[(LangGraph thread checkpoints)]
```

| Module | Input and output |
|---|---|
| `config` | Environment and .env to validated settings, collection names and fingerprints. |
| `ingest`, `omnibus` | Edition files and manifest to version and ordered chapter records. |
| `chunking` | One chapter to parent records and children with deterministic scoped UUIDs, exact offsets and separate descriptions. |
| `models` | Local text batches to validated dense, learned sparse and token vectors. Query-passage pairs to sigmoid cross-encoder scores. |
| `storage` | Parents to SQLite, children to named Qdrant vectors, verified staging build to alias. |
| `gemini` | Model-specific counts and typed JSON responses with persistent throttling, cache and offline gate. |
| `query` | Original question and relevant history to validated direct, rewrite, decompose or clarify action and explicit metadata filters. |
| `retrieval` | At most four independent searches to deduplicated candidates, then per-subquery top-five anchors with scores and rank provenance. |
| `context` | SQLite parents and anchors to merged, budgeted source spans and stable evidence IDs. |
| `generation` | Question and original evidence to structured answer, support assessment and source-owned citations. |
| `knowledge` | Indexed originals to optional summary hierarchy or typed graph and back to scoped child IDs. |
| `orchestration`, `conversation` | Bounded LangGraph transitions and durable SQLite checkpoints grouped by thread, schema and corpus build. |
| `evaluation`, `runtime`, `cli` | Frozen questions to per-run manifests, per-question JSONL and aggregate JSON. CLI commands wire those modules. |

## Controlled experiments

| ID | Published name | Boundaries | Embedding and reranking input |
|---|---|---|---|
| A | hp_recursive | Recursive | Original child |
| B | hp_semantic | Semantic | Original child |
| C | hp_semantic_contextual | Identical to B | Description plus original child |
| D | hp_recursive_contextual | Identical to A | Description plus original child |

A and D prefer paragraph, sentence and word boundaries in that order, then fall back to token offsets. B and C use adjacent sentence cosine from normalized BGE-M3 dense embeddings. In the final 40% of a window choose the lowest similarity below 0.55, preferring the later break on ties. Otherwise use the token cap. Long sentences are divided before encoding and recombined with a normalized sum. Re-use this rule unchanged for both semantic variants. Windowing uses the pinned fast BGE tokenizer with offset mappings and rechecks sliced lengths. Tokenizing a long chapter for offsets does not send the full chapter into the encoder. The 1,024-token model limit is checked before encoding and reranking. Contextual comparisons measure enrichment at both retrieval and reranking.

Each Qdrant point has a 1,024-dimensional cosine dense vector with HNSW m=16 and ef_construct=100, learned sparse weights without IDF, and on-disk 1,024-dimensional cosine MaxSim multivectors with m=0 and payload_m=0. The three parallel prefetch specifications share a filter. Dense ef=100, sparse dot product and exhaustive exact MaxSim each return up to 50. Native [zero-based RRF](https://qdrant.tech/documentation/search/hybrid-queries/#reciprocal-rank-fusion-rrf) uses k=61, equivalent to one-based 60 plus rank. Keep 30 per subquery. Retain every subquery association for duplicate children. Score query-specific pairs with `FlagReranker`, keep five per subquery and recover parents afterward. Scores are not calibrated probabilities. No dense candidate gate, IDF, quantization, rerank blending or threshold is applied.

Merge intersecting source intervals while retaining anchor provenance. Try full parents, then neighboring sentences, then exact child spans in within-query rank order across subqueries. Count the complete serialized prompt and reserve output. Missing coverage triggers correction or abstention. Citation IDs and metadata are verified against original intervals. A separate model check assesses support. Neither step proves entailment. Broad chapter questions do not guarantee exhaustive coverage. [Optional extensions](docs/knowledge.md) never replace core retrieval.

## Settings reference

Every `Settings` field can be set in uppercase. All settings except the key enter the run manifest. Hold settings fixed across A through D.

| Variables | Defaults and meaning |
|---|---|
| ROOT, QDRANT_URL, TIMEOUT | data, loopback port 6333, 60 seconds per external request |
| GEMINI_ENABLED, GEMINI_API_KEY, GEMINI_FLASH, GEMINI_LITE | Disabled, unset, Flash and Flash-Lite IDs above |
| RPM, DAILY_LIMIT | 5 and 100 shared requests including token counts and model checks |
| EMBED_MODEL, RERANK_MODEL, EMBED_REVISION, RERANK_REVISION | BAAI/bge-m3 and BAAI/bge-reranker-v2-m3 with full revision hashes in .env.example |
| DEVICE, BATCH, MAX_LENGTH, SEED | cpu, 8, 1024, 42 |
| PARENT, PARENT_OVERLAP, CHILD, CHILD_OVERLAP | 1500, 150, 400, 60 tokens |
| MIN_FRACTION, SIMILARITY, CONCURRENCY | 0.6, 0.55 and four concurrent retrieval queries |
| CONTEXT_WINDOW, OUTPUT_TOKENS | 16384 and 1024 Gemini tokens |
| RETRIES, HOPS, TOOL_CALLS, SECONDS, TOKEN_LIMIT | Two corrective retries, three retrieval rounds, 40 tool-budget units, 300 seconds and 64000 reserved tokens per turn. Deadlines are checked between calls and nodes. A running local inference cannot be preempted. |
| RECENT_TURNS, HISTORY_LIMIT | Keep four recent turns, summarize older history above 2048 tokens. Never cite history. |
| CLUSTER_SIZE, DEPTH, GRAPH_DEPTH | Eight leaves per cluster, four hierarchy levels and two graph hops |

## Verification and evaluation

```powershell
python -m pytest -q
$env:HP_TEST_SERVER="http://127.0.0.1:16333"
$env:HP_REAL_MODELS="1"
$env:HF_HUB_OFFLINE="1"
$env:RAGAS_DO_NOT_TRACK="true"
python -m pytest -q
ruff check src tests
```

Use an isolated 1.17.0 server for tests. They write `hp_test_*` collections. For a standalone fixture benchmark use a separate `ROOT`, a separate Qdrant instance and `hp fixture` followed by `hp ingest --experiment A` and `hp benchmark evaluation/synthetic.json --experiment A`. Never publish fixture aliases into a real collection database.

`evaluation/edition.json` contains development and held-out questions bound to the current fingerprint. Review the candidate spans manually before using results as research ground truth. Tune only on dev. A hit covers at least half a gold interval in the same source. Each distinct interval is credited once, each ranked row gains at most one binary credit. Interleave subqueries by rank and deterministic query ID. Measure recall, precision with fixed K denominator, reciprocal rank and nDCG at 30 and 5. Span citation metrics approximate support and coverage. RAGAS 0.4.3 uses Flash and local BGE for faithfulness, answer relevance and correctness. Review judge outputs manually. Diagnostics `raw`, `dense`, `sparse`, `colbert` and `no-rerank` and optional extensions must be reported separately. Benchmark uses raw questions and declared scopes without a cloud call. It includes independent branch timings and fused search.

Private `ROOT/runs` reports include package versions, settings, source digest, corpus fingerprint, split, timings, client RSS, free disk, actual SDK token counts and failures. Local-only cost is zero. API cost is unknown when billing cannot be verified. Run outputs, caches, checkpoint databases and local server logs are sensitive. Do not commit or publish them.
