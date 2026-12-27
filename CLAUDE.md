# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

`hp-rag` answers questions about the seven Harry Potter novels with verified book/chapter citations. Python 3.12 package in `src/hp_rag`, a React/TypeScript dashboard in `web/`, Qdrant for vectors, SQLite for everything else.

## Commands

Run from the repo root. `.venv` is the CPU environment (tests, lint, CLI). `.venv-gpu` has CUDA PyTorch and is for GPU inference and the benchmark scripts.

```powershell
uv pip install -c requirements.lock -e ".[models,web,test]"      # always install against the lock

.\.venv\Scripts\python.exe -m pytest -q                          # full suite, under a minute, no services needed
.\.venv\Scripts\python.exe -m pytest -q tests/test_optimized.py  # one file
.\.venv\Scripts\python.exe -m pytest -q tests/test_optimized.py -k "<name>"
.\.venv\Scripts\python.exe -m ruff check src tests scripts

powershell -NoProfile -File scripts/start-local.ps1 -ReuseExisting  # native Qdrant 1.17.0 from .runtime/server
.\.venv\Scripts\hp-rag.exe query "In book 3, who teaches Harry the Patronus Charm?"
.\.venv\Scripts\hp-rag.exe chat --thread <name>
.\scripts\chat-gpu.ps1                                           # chat with BGE on CUDA

.\.venv\Scripts\python.exe -m uvicorn hp_rag.web:app --host 127.0.0.1 --port 8791   # one worker, loopback only
npm --prefix web run dev      # Vite on 5173, proxies /api to 8791
npm --prefix web run build    # tsc --noEmit + vite build; uvicorn serves web/dist if present at startup
npm --prefix web test         # Playwright; needs the API, Vite and installed Chrome
```

Index lifecycle: `hp-rag prepare <pdf>` → `validate` → `ingest` (resumable per chapter) → `inspect` → optional `index raptor|graph|both`. `status` reports ingest progress. `migrate` and `maintain` only preview unless given `--apply`.

Global CLI flags (`--provider`, `--offline`, `--profile`) go before the subcommand.

Some tests are skipped unless `HP_TEST_SERVER` points to a **separate, empty** Qdrant 1.17.0 (never the one holding the real index) and `HP_REAL_MODELS=1` is set. Don't run real-model tests while indexing; memory pressure has caused native crashes.

`scripts/compare_pipelines.py evaluation/edition.json --split dev` compares the optimized and legacy pipelines (see `docs/pipeline.md`). Other benchmark runners are in `scripts/`; `profile_matrix.py`, `storage_matrix.py` and `character_matrix.py` print a plan unless given `--run`.

## Architecture

### Entry points

The CLI (`cli.py` → `runtime.py`) and `api.open_assistant()` both construct an `orchestration.Assistant`. `web.py` normally runs `open_assistant` in a fresh process per turn, so model memory is released, and streams `tracing.Trace` events as SSE to the React Flow workflow view. Changing stage names or event shapes affects `tracing.py`, `web/src/Workflow.tsx` and `web/src/chat.ts` together.

### Two pipelines, one graph

`Assistant.__init__` builds a LangGraph `StateGraph`. Its nodes depend on `PIPELINE_MODE`:

- `optimized` (default): `optimized.build_nodes` replaces the nodes, edges and finalizer. One structured planning call, per-part assessment for complex questions, joint claim verification, and at most one corrective retrieval. LLM calls go through `Providers.primary_ask`, which tries `LLM_PROVIDER` and then `LLM_FALLBACKS` in order.
- `legacy`: node functions defined inside `Assistant.__init__`, using `query.py`, `generation.py`, `claims.py` and `facets.py`. LLM calls go through `task(llm, name)` and honor `TASK_PROVIDERS`, with no provider fallback.

Both share retrieval, reranking, context building, the `wrap` stage wrapper (which turns expected errors into `failure`/`failure_stage` instead of raising) and the per-question budgets in `Assistant.charge`. Check which mode a behavior belongs to before editing. `create()` in `tests/test_workflow.py` defaults to `legacy`; pass `pipeline_mode="optimized"` for the other.

### Retrieval and evidence

- Chapters are split into parents (up to 1,500 tokens, SQLite) and children (up to 400 tokens, Qdrant). All spans are half-open character offsets into the cleaned chapter text, and IDs derive from them.
- `retrieval.py` runs the dense/sparse (optionally ColBERT) search fused with RRF inside Qdrant, plus a lexical supplement when its FTS file exists (`scripts/build_lexical.py`). `rerank` applies the cross-encoder, then `context.py` recovers parents, merges overlaps and fits the token budget.
- RAPTOR and graph indexes (`raptor.py`, `graph.py`, `routing.py`) only *navigate*: they return original child IDs that are fused with the hybrid results. Generated summaries and graph text must never reach the reranker, prompt evidence or citations.
- Citations are resolved server-side from evidence IDs; answers that fail verification become partial answers or abstentions.

### Identity and invalidation

Most stored state is content-addressed, so seemingly small edits can orphan expensive work:

- `storage.build_id` hashes the corpus version and the chunking/embedding settings into the collection name. The CLI and API refuse to run unless the `hp_semantic` alias points to that build. Changing those settings means a full re-ingest.
- `indexes.signature` hashes the prompts, model identities and settings for auxiliary snapshots. Editing the RAPTOR/graph prompts or changing related settings (including `CONTEXT_WINDOW` and `OUTPUT_TOKENS`) makes published snapshots unreadable; a full rebuild takes hours of local inference.
- `chat.pipeline_version` hashes every `src/hp_rag/*.py` file, so any source edit invalidates the interactive cache. This is intended.
- Published builds are immutable. FP16 variants are separate collections and never move the alias.

### Providers

`providers.py` dispatches to Ollama profiles (`qwen`, `ollama`) and cloud adapters (`gemini`, `openai`, `groq`, `nvidia`). The cloud adapters subclass `RemoteModel` in `gemini.py`, which owns quotas, retries and response caching; `openai_provider.strict_schema` is shared for structured output. A new provider also has to be added to the `Provider` literal and settings in `config.py`, the CLI choices, `indexes.signature` and `web.profiles`.

`OFFLINE=true` must block every cloud call, including fallbacks and task overrides.

### Resource coordination

The target machine has a 6 GB GPU and about 14 GB RAM. `performance.lease` serializes processes that share `ROOT` through `data/workloads.sqlite` (interactive, then evaluation, then indexing). With `GPU_POLICY=exclusive` and `RELEASE_MODELS=true`, models are unloaded between stages. Run only one indexing or benchmark process at a time.

## Conventions

- Settings come from `config.Settings`; environment variables override `.env`. In tests, pass `_env_file=None`, or the developer's `.env` leaks in.
- Tests use the synthetic corpus in `tests/sample_books.py` and the mocks in `tests/test_workflow.py`, not book text.
- `data/` (corpus, indexes, caches, run logs) is private and gitignored. Don't put book text in tests, logs, run reports or commits.
- `evaluation/*.json` gold spans are tied to the supported omnibus edition's offsets.

## Documentation caveat

`README.md` partly predates the optimized pipeline: it describes Qwen as the default and says there is no automatic provider fallback. For current defaults, trust `config.py` and `docs/pipeline.md`. Its phase and benchmark sections are historical records.
