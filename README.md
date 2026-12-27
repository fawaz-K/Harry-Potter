# Harry Potter Advanced RAG Assistant

Ask about the seven novels, follow up in the same conversation and inspect the original book and chapter behind each answer. Qwen via local Ollama is the new development default. Generic Ollama, Gemini and OpenAI share the same query, evidence and verification pipeline. The original hybrid search works on its own. Optional RAPTOR and GraphRAG indexes help locate passages.

**Validation status** The existing seven-book hybrid index passed inspection. Both auxiliary indexes have been built and queried on a 14-passage pilot. Full-corpus auxiliary coverage and quality remain unverified. See [local evaluation](#local-evaluation).

[Web dashboard](#web-dashboard) · [First-time setup](#first-time-setup) · [Run the assistant](#run-the-assistant) · [Use the chat](#use-the-chat) · [How the pipeline works](#how-the-pipeline-works) · [Troubleshooting](#troubleshooting)

## Web dashboard

Chat with the novels and inspect the search behind each response. The React and TypeScript dashboard uses the same Python assistant, providers, LangGraph checkpoints, Qdrant collection and optional SQLite indexes as the CLI.

![Local chat and the live React Flow diagram before a question](docs/dashboard.png)

### Run locally

Complete [first-time setup](#first-time-setup) if you need a corpus or index. Start Qdrant and your selected model service. With Python 3.12, the project environment activated and Node.js 22.12+ or 24 available, run these commands from the repository root.

~~~sh
python -m pip install -c requirements.lock -e ".[models,web,test]"
npm --prefix web ci
npm --prefix web run build
python -m uvicorn hp_rag.web:app --host 127.0.0.1 --port 8791
~~~

Open [the dashboard](http://127.0.0.1:8791). Uvicorn serves the compiled site when `web/dist` exists at startup. For development, run the same Python command and start the frontend in a second terminal with `npm --prefix web run dev`. Open [the Vite development server](http://127.0.0.1:5173). It forwards `/api` to port 8791. Use one Uvicorn worker. Keep both servers on loopback because the app has no sign-in and returns private excerpts.

### Use the dashboard

* Choose the provider and configured model in the header. The default follows the configured answer profile, normally Qwen. Settings and the composer share the retrieval selector. Settings also switches the theme.
* Press Enter to ask or Shift+Enter for a new line. Local Ollama profiles stream a provisional draft. Verification can revise or discard it. Structured Gemini and OpenAI calls retain their existing cache and return a complete response. The final answer replaces any draft.
* Expand a citation for its chapter, passage and character offsets. Expand the time below a reply for total, retrieval, reranking, generation, first answer token, passage count, strategies and model. A dash means no measurement was available.
* Use **View trace** to revisit a turn. Select a node to see its measured runs and expand records to inspect queries, scores, graph links, tree summaries or evidence. Drag the canvas, zoom, use the minimap, fit the architecture or reset to 100%. Drag the divider or use its arrow keys. The workflow can fill the window or collapse. Narrow screens switch between tabs.
* **New chat** creates a fresh thread. **History** reopens turns saved locally in this browser's IndexedDB, including retrieved text. History is separate for each browser origin. Clearing site data removes the local copies. Python keeps LangGraph memory under `web-<conversation UUID>` in `data/threads.sqlite`.

![Two real Qwen turns with chapter links and a completed hybrid search](docs/conversation.png)

### Profiles and routing

Keep credentials in the environment. The server honors `OFFLINE`, `GEMINI_ENABLED`, model names, quotas, context limits and `TASK_PROVIDERS`. Selecting a different provider changes that turn's default and answer profile. Explicit overrides for other tasks still apply. A cloud profile can send conversation context and source passages to that service. The selector disables unavailable cloud profiles. Ollama verifies local model identity at inference time.

Web turns default to automatic routing. `RAPTOR_ENABLED` and `GRAPH_ENABLED` control what the router can add. Automatic routing skips unpublished or incompatible branches and logs a warning. Manual choices force hybrid alone or hybrid plus either or both auxiliary branches for one request. They require matching published snapshots. For a local pilot with **existing** two-per-book snapshots, set these process variables in PowerShell before starting Uvicorn.

~~~powershell
$env:LLM_PROVIDER = 'qwen'
$env:OFFLINE = 'true'
$env:INDEX_SAMPLE = '2'
$env:RAPTOR_ENABLED = 'true'
$env:GRAPH_ENABLED = 'true'
$env:BATCH = '2'
$env:RELEASE_MODELS = 'true'
~~~

Use `INDEX_SAMPLE=0` for full-corpus snapshots. See [auxiliary indexes](#auxiliary-indexes) before enabling either feature. The web server never builds or republishes indexes.

### Live workflow and API

The [FastAPI adapter](src/hp_rag/web.py) opens [the existing text interface](src/hp_rag/api.py) in a fresh process for each turn. Process exit releases native allocations even when a model library retains memory. This adds cold-start time. A second simultaneous turn gets HTTP 409. Closing the tab does not cancel an in-flight invocation. Avoid running the app during heavy indexing on memory-constrained machines.

1. `GET /api/config` returns profile names, model IDs, enabled flags, the default profile, task overrides and auxiliary settings.
2. `POST /api/chat` accepts JSON and returns a UTF-8 `text/event-stream`. Use a fresh conversation UUID for a new thread and reuse it for follow-ups. The browser uses streaming fetch so the question stays in the POST body.

~~~json
{
  "conversation_id": "6d4e50b2-9887-4593-8b1a-446c0879d8a2",
  "question": "Where did the Dursleys live in book 1?",
  "provider": "qwen",
  "strategy": "auto"
}
~~~

Providers are `qwen`, `ollama`, `gemini` and `openai`. Strategies are `auto`, `hybrid`, `raptor`, `graph` and `both`. Questions accept 1–4,000 characters. HTTP 400 indicates a disabled profile and 422 indicates invalid input.

Each SSE data record is one JSON object. Ignore keepalive comments. [Tracing](src/hp_rag/tracing.py) selects execution metadata without serializing prompts, keys or hidden model reasoning.

| Field | Meaning |
|---|---|
| `request_id`, `conversation_id` | Server-generated turn UUID and caller-supplied thread UUID |
| `stage`, `event` | Component and lifecycle event |
| `status` | `running`, `completed`, `skipped` or `failed`. Unvisited nodes begin pending. |
| `timestamp`, `duration` | UTC ISO timestamp and measured seconds, zero on starts and skips |
| `metadata` | Stage details, provisional `draft` text or terminal `result` and `summary` |

Streams begin with `pipeline_started`. Stages emit `stage_started`, `stage_completed`, `stage_skipped` or `stage_failed`. Search emits `query_started`, `query_results` and `retrieval_results`. Each `answer_token` carries the decoded draft so far. Only consume the terminal `pipeline_completed` result as final. Check `verified`, `insufficient_evidence` and `sources`. A `pipeline_failed` event reports a safe error and failure stage.

The [React Flow canvas](web/src/Workflow.tsx) uses these events for node colors and moving arrows. Qdrant runs dense, sparse and ColBERT prefetches with RRF in one native call per query. They share one measured state. The API reports fused counts and scores, with no separate prefetch counts or timings. After encoding, auxiliary lookups can overlap Qdrant. The diagram shows their fusion into original passages after native results arrive. Use the lookup timers in the performance record to measure work that ran in parallel. The inspector retains repeated attempts. Retrieval includes encoding and model release. First-token time starts at generation and ends at the first decoded answer text.

![Chrome during a live Qwen request with all three searches complete and reranking in progress](docs/live-workflow.png)

### Dashboard checks

Run `python -m pytest -q` and `python -m ruff check src tests scripts` in the activated environment. With the API, Vite and Google Chrome available, run `npm --prefix web test` for browser controls. For a live turn, use the following in PowerShell with both auxiliary snapshots configured.

~~~powershell
$env:LIVE_QUESTION = 'In book 1 chapter 1, how is Mrs. Potter related to Mrs. Dursley?'
$env:LIVE_STRATEGY = 'both'
npm --prefix web test
~~~

Set `TRACE` to a comma-separated list of private SSE files from verified Qwen requests to test citation expansion, earlier traces and history without new inference. Paths are relative to `web/`. Unset the test variables when finished. Keep captures outside Git. They contain questions and private source text.

The Python suite passed 59 tests with four optional integration skips. Ruff, pip dependency checks and the production frontend build passed. Tests include isolation, skipped stages, overlapping native searches, retries, safe failures and unexpected worker exit. All three Chrome tests passed. One submitted a live Qwen question with all branches enabled and checked the active reranking edge. The other two covered model and strategy selection, mobile switching, theme, workflow controls, stage details, archived turns and source expansion using recorded local responses.

These live HTTP checks used offline local Qwen, real CPU BGE models, the published seven-book hybrid index and 14-child auxiliary pilot. The times are individual observations during development with different batch sizes and background load. They are unsuitable for comparing strategies. “Verified” means the existing evidence checks accepted the answer.

| Question or topic | Searches | Total | Outcome |
|---|---|---:|---|
| Greeting | None | 5.0 s | Direct response. Retrieval and generation skipped. |
| Dursleys' address in book 1 | Hybrid | 148.4 s | Verified. Book 1, chapter 1. Fourteen draft updates. |
| “What street did they live on?” in the same thread | Hybrid | 79.7 s | Verified. Privet Drive. The rewrite was broader than necessary. |
| Mrs. Potter's relationship to Mrs. Dursley | Hybrid + GraphRAG | 76.9 s | Verified. The graph returned a family edge. |
| Summary of the Dursleys' attitude at the start of book 1 | Hybrid + RAPTOR | 78.3 s | Verified. Two level-one summary matches led to original passages. |
| Arrest and occupation in book 4, chapter 1 | Hybrid + GraphRAG | 115.8 s | Verified. Two overlapping subqueries each returned 26 hits. The answer identified Frank Bryce and his job. |
| Compare the openings of books 1 and 5 and identify the shared street | Hybrid + RAPTOR + GraphRAG | 292.6 s | Abstained after one corrective search. Both books reached context, but the evidence check still failed. Generation and verification were skipped. |

The first four searches used the initial in-process adapter. After observing retained memory over repeated turns, the web adapter moved inference into a process per turn. The multi-hop and cross-book checks used this isolation. Live cloud calls were excluded. Auxiliary coverage remains limited to the published sample.

## First-time setup

Run the commands from the cloned repository root. You need Python 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/), [Docker](https://docs.docker.com/get-started/get-docker/) or a native Qdrant 1.17.0 server, and your own copy of the source books. The CPU setup targets Windows x64, Apple silicon Macs and Linux. The corpus, credentials, indexes and downloaded model weights are kept outside Git. [PyTorch 2.8 platform builds](https://pypi.org/project/torch/2.8.0/#files).

### 1. Install the application

Windows PowerShell

~~~powershell
uv venv --python 3.12 .venv
. .\.venv\Scripts\Activate.ps1
uv pip install -c requirements.lock -e ".[models]"
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
~~~

macOS or Linux (Bash or Zsh)

~~~bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -c requirements.lock -e ".[models]"
test -f .env || cp .env.example .env
~~~

If you already installed the project, activate its virtual environment and run `uv pip install --no-deps -e .` to register the `hp-rag` command. Repeat inside your GPU environment if you use it.

### 2. Configure the API provider

Open `.env` and choose a profile. Shell settings override the file. Existing installations keep their choice. The CLI accepts `--provider qwen|ollama|gemini|openai` before the command. `--offline` selects Qwen unless an explicit provider flag is given. The `index` command defaults to Qwen even with a legacy cloud chat configuration. Never put real keys in `.env.example`.

**Local Qwen on Windows**

Install [Ollama for Windows](https://ollama.com/download/windows), start the app or run `ollama serve` if needed. If the installed server cannot load the [selected Q4_K_M model](https://ollama.com/library/qwen3.5:4b-q4_K_M), update Ollama from the same source. Run these commands in the activated environment.

~~~powershell
ollama --version
ollama pull qwen3.5:4b-q4_K_M
python scripts/probe-ollama.py
ollama ps
nvidia-smi
~~~

Alternatively `.\scripts\setup-qwen.ps1` checks for the CLI, installs it with winget if missing, starts a loopback server if necessary, pulls the model if missing and runs the probe. No existing models are removed. The probe uses synthetic text.

~~~dotenv
LLM_PROVIDER=qwen
OFFLINE=true
QWEN_MODEL=qwen3.5:4b-q4_K_M
OLLAMA_URL=http://127.0.0.1:11434
LOCAL_CONTEXT=4096
LOCAL_DEVICE=auto
ALLOW_CPU_FALLBACK=true
DEVICE=cpu
RELEASE_MODELS=true
~~~

For **generic Ollama**, choose `LLM_PROVIDER=ollama` and `OLLAMA_MODEL=llama3.2:latest` or another locally installed chat model with JSON schema support. Both profiles use the same [chat API](https://docs.ollama.com/api/chat) and [structured outputs](https://docs.ollama.com/capabilities/structured-outputs). The client accepts loopback HTTP only, ignores proxies, checks local model identity and rejects remote models. For additional isolation set `OLLAMA_NO_CLOUD=1` on the Ollama server and restart it. `OFFLINE=true` blocks external LLM adapters including task overrides. Pre-cache BGE weights and set `HF_HUB_OFFLINE=1` to avoid model downloads. No automatic provider or model fallback occurs.

**Cloud profiles** require `OFFLINE=false`. The chosen service receives the task inputs, including questions, conversation context and book excerpts. Cloud indexing can send the entire corpus and incur charges. Choose it only with appropriate authorization.

**Gemini Developer API**

~~~dotenv
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key
GEMINI_ENABLED=true
~~~

Gemini uses `GEMINI_LITE` for analysis and `GEMINI_FLASH` for answers and verification. Use a billing-disabled Google project for free-tier use. Keep `GEMINI_QUOTA_PROJECT` stable when rotating keys in the same project. [Get a Gemini API key](https://ai.google.dev/gemini-api/docs/api-key).

**OpenAI API**

~~~dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-4.1-mini
~~~

OpenAI uses `OPENAI_MODEL` for analysis, answers and verification. Choose a Responses API model with Structured Outputs support if you change it. OpenAI API billing is separate from a ChatGPT subscription. Keep `OPENAI_QUOTA_PROJECT` stable when rotating keys in the same project. [Create an OpenAI API key](https://platform.openai.com/api-keys) · [OpenAI API quickstart](https://developers.openai.com/api/docs/quickstart) · [API billing](https://help.openai.com/en/articles/9039756-managing-billing-for-chatgpt-and-the-api-platform).

The default local limit per provider and project is 5 requests per minute and 100 per UTC day. Adjust `RPM` and `DAILY_LIMIT` for your project. Shell environment variables take precedence over `.env`. Restart chat after changing providers. The existing index works with either one.

### 3. Prepare the books

Place the supported omnibus PDF that you have rights to use at `data/corpus/harrypotter.pdf`. The PDF reader verifies the edition by checksum and writes seven text files and a manifest to `data/corpus`.

~~~sh
hp-rag prepare data/corpus/harrypotter.pdf
hp-rag validate
~~~

If you already have a prepared corpus, copy its `manifest.json` and the files it references into `data/corpus` and run `hp-rag validate`.

For other editions, prepare seven UTF-8 text files with a `## Chapter Title` heading before each chapter. Create `data/corpus/manifest.json` with a `books` array of seven entries ordered by `book_id` from 1 to 7. For each entry, include `book_id`, `title`, `edition`, `path` relative to the manifest, `sha256` of the original file bytes, and `chapters`, a list of the heading titles in order. Run `hp-rag validate` to check the hashes and chapter order. The supplied evaluation data is tied to the supported omnibus edition's text and offsets.

### 4. Start Qdrant and build the index

Run this once with Docker running. The named volume preserves your index across restarts.

~~~sh
docker run -d --name hp-rag-qdrant -p 127.0.0.1:6333:6333 -v hp-rag-qdrant-data:/qdrant/storage -e QDRANT__TELEMETRY_DISABLED=true qdrant/qdrant:v1.17.0
~~~

If you already run Qdrant 1.17.0, set `QDRANT_URL` in `.env` to its HTTP address. On Windows, you can also put `qdrant.exe` from the [Qdrant 1.17.0 release](https://github.com/qdrant/qdrant/releases/tag/v1.17.0) in `.runtime/server/` and run `.\scripts\start-local.ps1`. [Qdrant local setup](https://qdrant.tech/documentation/quickstart/).

With Qdrant ready, run the local indexing and verification commands. The first run downloads pinned BGE model files from Hugging Face. Keep `DEVICE=cpu` for the default setup.

~~~sh
hp-rag ingest
hp-rag inspect
~~~

Run one indexing process at a time. Use `hp-rag status` to check progress from another terminal. If indexing is interrupted, rerun `hp-rag ingest` to resume. When restoring an existing index, keep its Qdrant data, `data/parents.sqlite` and the matching corpus together.

## Run the assistant

Open a terminal in the project root and activate the virtual environment in that terminal. On Windows PowerShell, run `. .\.venv\Scripts\Activate.ps1`. On macOS or Linux, run `source .venv/bin/activate`. Make sure Qdrant is running. If you stopped the Docker container, restart it with `docker start hp-rag-qdrant`.

~~~sh
hp-rag chat
~~~

From Windows PowerShell, you can also run `.\.venv\Scripts\hp-rag.exe chat` directly from the project root.

### Run on an NVIDIA GPU on Windows

With a CUDA 12.8-compatible NVIDIA driver installed, create the GPU environment in PowerShell after configuring your provider, preparing the books and starting Qdrant. Install the same project into it using the CUDA build of PyTorch. [PyTorch 2.8 installation options](https://pytorch.org/get-started/previous-versions/#v280).

~~~powershell
uv venv --python 3.12 .venv-gpu
uv pip install --python .venv-gpu/Scripts/python.exe "torch==2.8.0+cu128" --index-url https://download.pytorch.org/whl/cu128 --no-deps
uv pip install --python .venv-gpu/Scripts/python.exe -c requirements.lock -e ".[models]" "torch==2.8.0+cu128"
uv pip check --python .venv-gpu/Scripts/python.exe
~~~

Cache both BGE models once before using the GPU launcher. If you still need to build the index, set `$env:DEVICE = 'cuda:0'` and run `.\.venv-gpu\Scripts\hp-rag.exe ingest` followed by `.\.venv-gpu\Scripts\hp-rag.exe inspect`.

~~~powershell
.\.venv-gpu\Scripts\python.exe -c "from hp_rag.config import Settings; from hp_rag.models import weights; cfg = Settings(); weights(cfg); weights(cfg, rerank=True)"
.\scripts\chat-gpu.ps1
~~~

The GPU launcher sets the BGE device to CUDA. Ollama manages its own GPU independently. With a 6 GB RTX 4050 use the CPU Python environment for BGE first. If sharing CUDA, the local profile disables concurrent preloading, unloads its own Ollama model before retrieval and releases the encoder before the reranker. For separate placement set `EMBED_DEVICE` and `RERANK_DEVICE` to `cpu` or `cuda:0`. Both inherit `DEVICE`. Local profiles release BGE models between stages by default to reduce RAM pressure. Keeping both resident can be faster on hosts with ample memory.

Start with `BATCH=4` for constrained systems. `LOCAL_DEVICE=auto` reports CPU spill. `gpu` or `ALLOW_CPU_FALLBACK=false` requires all model bytes on GPU. `cpu` requests zero GPU layers and checks placement. This is checked after inference using Ollama's running model report. Confirm with [ollama ps](https://docs.ollama.com/faq) and `nvidia-smi`. The 4,096-token local cap is independent of the model's advertised maximum. Measure memory and latency again before raising it. The lighter `qwen3:4b-instruct-2507-q4_K_M` was unnecessary on the tested machine.

Monitor system RAM and Windows commit usage as well as VRAM. During sustained indexing the Ollama runner reached about 14.3 GB private memory even though its model was entirely on the GPU. The local Qdrant service became unavailable during this period. It was restarted and the published collection passed inspection. `UNLOAD_INTERVAL=40` now releases the local model periodically to bound accumulation. Set it lower under pressure or to zero to disable periodic releases. The next call pays for a reload. With `RELEASE_MODELS=true` the indexer also unloads the LLM before embedding summaries. Avoid concurrent real-model tests and indexing.

## Use the chat

Try asking these questions in order.

1. **“In book 3, who teaches Harry the Patronus Charm?”** Naming a book limits the search to that book.
2. **“Why does Harry ask him for help?”** The assistant uses the conversation to resolve “him” and searches the books for evidence.
3. **“How does Harry use the charm later in the series?”** This invites an answer that draws on several books.

The terminal prints each reply as JSON. Read `answer` for the response. Match the IDs in `citations` to entries in `sources` to find the book, chapter and exact character range in the cleaned chapter text. If `insufficient_evidence` is true, try narrowing the question or naming a scene. If `failure` is populated, `failure_stage` identifies where processing stopped.

Type `/quit` to exit. To continue a conversation across sessions, give it a name when you start it and use that same name when you return.

~~~sh
hp-rag chat --thread patronus
~~~

To ask a single question and exit automatically, run this from an activated virtual environment.

~~~sh
hp-rag query "In book 3, who teaches Harry the Patronus Charm?"
~~~

From Windows PowerShell, this command works directly from the project root without activation.

~~~powershell
.\.venv\Scripts\hp-rag.exe query "In book 3, who teaches Harry the Patronus Charm?"
~~~

## How the pipeline works

### System architecture

The assistant builds a local index of the seven novels during setup. Each time you ask a question, it searches that same index and checks the answer against the passages it found.

~~~mermaid
flowchart TD
  subgraph Offline
    A[Verified text and chapters] --> B[Semantic parents and children]
    B --> P[SQLite parents and offsets]
    B --> C[BGE-M3]
    C --> D[Qdrant dense + sparse + ColBERT]
    D -->|children and dense vectors| R[Recursive cluster summaries]
    D -->|children| G[Entities and supported links]
    G --> H[Louvain communities and reports]
    R --> S[Versioned auxiliary SQLite snapshots]
    H --> S
  end
  subgraph Online
    Q[Question and thread] --> T[Analysis, scope and strategy]
    T --> V[Hybrid retrieval and native RRF]
    D --> V
    T -->|as needed| U[Tree and/or graph lookup]
    S --> U
    U -->|original child IDs| F[Rank fusion and deduplication]
    V --> F
    F --> X[Cross-encoder rerank]
    X --> Y[Recover parents, merge and budget]
    P --> Y
    Y --> Z[Assess, generate, verify citations]
    Z -->|bounded correction| T
    Z --> O[Verified answer or abstention]
  end
~~~

### Preparing the books

The assistant links each short excerpt (the **child**) to a longer passage (the **parent**). That lets it find a specific line of dialogue and read the surrounding scene to identify the speaker.

| Stage | What happens |
|---|---|
| [Load the text](src/hp_rag/ingest.py) | The [PDF reader](src/hp_rag/omnibus.py) checks the edition, follows the bookmarks and separates the novels into 198 numbered chapters and an epilogue. The loader validates file hashes and chapter order. |
| [Split each chapter](src/hp_rag/chunking.py) | BGE-M3 compares adjacent sentences to find changes in meaning. Parents hold up to 1,500 tokens with 150 tokens of overlap. Children hold up to 400 tokens with 60 tokens of overlap. Every passage stays inside its chapter and retains its original offsets. |
| [Encode the children](src/hp_rag/models.py) | Local BGE-M3 creates a dense vector for meaning, sparse weights for important terms and token vectors for detailed phrase matching. |
| [Publish the index](src/hp_rag/storage.py) | Qdrant stores the child vectors and source references. SQLite stores the parents and chapter checkpoints. The app verifies source coverage and parent links before publishing the index as `hp_semantic`. |

With the supported omnibus and default settings, the index covers **7 books, 199 sections, 1,692 parent passages and 7,530 searchable children**. Indexing runs locally and can resume from the last completed chapter.

### Answering a question

1. **Understand the request.** The [query analyzer](src/hp_rag/query.py) uses the configured model to resolve follow-ups, identify explicit book and chapter limits and split complex questions into up to four searches. It asks for clarification when the request is ambiguous.
2. **Find relevant passages.** [Qdrant](src/hp_rag/retrieval.py) searches for meaning, important terms and close token matches using dense, sparse and ColBERT search together. Each contributes up to 50 hits. Reciprocal rank fusion combines their rankings into up to 30 candidates per search.
3. **Rerank the matches.** Local BGE-Reranker-v2-M3 reads each question and candidate together, then selects up to five children per search.
4. **Recover the surrounding scene.** The [context builder](src/hp_rag/context.py) loads parents, merges overlaps and tries full passages, neighboring sentences and finally complete child anchors in round-robin rank order. It logs dropped anchors. The budget includes the answer. Cloud-only runs default to 16,384 tokens. Gemini counts tokens via its API. OpenAI uses `tiktoken` locally after its first vocabulary download. Ollama uses a conservative English estimate, requests no truncation and checks measured prompt usage. Oversized requests or incomplete generations fail explicitly.
5. **Answer and verify.** The [generator](src/hp_rag/generation.py) drafts a response using the selected evidence and configured model. The app validates the citation IDs and checks whether the cited passages support the claims. [LangGraph](src/hp_rag/orchestration.py) can request a focused follow-up search if evidence is missing. If support remains insufficient, the assistant says so.

By default, LangGraph allows up to three rounds of retrieval per question. Revising a draft and refining a search share a budget of two retries.

[Conversation memory](src/hp_rag/conversation.py) keeps each thread separate in SQLite. When a long conversation exceeds its history budget, the assistant summarizes older turns and keeps the four most recent ones. Conversation history helps interpret questions. The retrieved book passages supply the evidence.

### Example question

> **Question** — In book 3, who teaches Harry the Patronus Charm?
>
> **Illustrative answer** — Remus Lupin teaches Harry the Patronus Charm.
>
> **Source** — *Harry Potter and the Prisoner of Azkaban*, Chapter 12, “The Patronus”.

“Book 3” limits the search to one novel. A short excerpt can locate the charm lesson. The surrounding passage identifies the teacher, giving the assistant evidence to check the name before citing the chapter.

## Auxiliary indexes

Switching answer models never changes the base collection name. Start with a pilot using the first two children per book. These PowerShell commands assume an activated environment, running Qdrant and Ollama, the verified base index and cached model weights.

~~~powershell
$env:LLM_PROVIDER = 'qwen'
$env:OFFLINE = 'true'
$env:INDEX_SAMPLE = '2'
hp-rag inspect
hp-rag index both
$env:RAPTOR_ENABLED = 'true'
$env:GRAPH_ENABLED = 'true'
hp-rag query "In book 1 chapter 1, how is Mrs. Potter related to Mrs. Dursley?"
hp-rag query "Summarize the Dursleys' attitude to strange things at the opening of book 1 chapter 1."
~~~

Use `hp-rag index raptor` or `hp-rag index graph` for one independent build. For the entire corpus set `$env:INDEX_SAMPLE = '0'` and run `hp-rag index both`. Keep the same sample size and indexing profiles when reading. Only enable published indexes. Both features default off. The pilot is deliberately biased toward opening scenes.

On Windows `.\scripts\index-local.ps1 -Background -Benchmark` runs the full build and then the two local evaluation splits. Omit `-Background` to run in the foreground or `-Benchmark` to build only. It uses the CPU virtual environment, batch four, cached weights and Qwen for every LLM task. Follow the printed log with `Get-Content -LiteralPath '<log path>' -Tail 10 -Wait`. Keep the computer awake and the two services running. A full build involves thousands of local calls. Run one writer at a time.

### Storage, checkpoints and recovery

- [Auxiliary storage](src/hp_rag/indexes.py) reads the immutable published children and dense vectors. It checks the offsets, text, hashes and book coverage against the local manifest. It makes no Qdrant writes. Run `hp-rag inspect` to verify the base parents and checkpoints separately.
- `data/auxiliary.sqlite` holds private text, summaries, graph records and embeddings. Each completed generation and embedding has a content-addressed checkpoint in `work`. Keys include the task profile, local model digest and server version, prompt fingerprint, generation and build settings. Changed inputs are recomputed. Tree clustering and graph topology are rebuilt from the cached work. Keep this database private alongside the matching corpus, parents and Qdrant data.
- After an interruption rerun the same command. Cache hits and saves are reported. Only a validated snapshot is published by switching its `active` pointer in a transaction. Full and sample snapshots are separate. Existing snapshots remain available. A stale or corrupt snapshot raises an error. Back up the database with the writer stopped before maintenance. There is no automatic pruning.

### RAPTOR

[Recursive summaries](src/hp_rag/raptor.py) follow the [RAPTOR paper](https://arxiv.org/abs/2401.18059) with deterministic, bounded cosine clustering suitable for local hardware. At each level, group the nearest available BGE vectors, summarize complete groups, embed their summaries and repeat. Singletons carry forward. This variant uses hard clusters and can end in a forest. Generated names are screened against inputs. A failed summary check triggers a shorter or more constrained retry, then a logged extractive navigation fallback. These checks cannot guarantee factual accuracy.

`CLUSTER_METHOD=seed` compares with the first member, while `centroid` updates the center after each addition. Defaults are `CLUSTER_THRESHOLD=0.35`, `CLUSTER_SIZE=4`, `TREE_DEPTH=4`, `TREE_STOP=1` remaining node and `SUMMARY_TOKENS=160`. Lack of a fitting group also stops recursion. `TREE_SEARCH=per_level` interleaves levels. `collapsed` ranks all levels together. Nodes retain child links and underlying original IDs. Descendant passages are ranked by query similarity and restricted to the requested books and chapters.

### GraphRAG

The [graph implementation](src/hp_rag/graph.py) adapts [Microsoft's GraphRAG methodology](https://microsoft.github.io/graphrag/index/overview/) with NetworkX and SQLite. It uses one Louvain partition with bounded reports per community, without a separate graph service or the Microsoft CLI. Qwen extracts typed entities, descriptions and directed relationships from individual original children. Both endpoints must exist in the text and in the recovered source quote. The validator accounts for typography, can recover a complete sentence around a quote, checks relation cues and preserves original chapter offsets. No wiki or external facts are imported.

Case, punctuation and Unicode are normalized. Exact multiword names of the same kind may link across chapters. Short names, titles and events remain chapter-scoped. Explicit aliases are traversable links with evidence. Ambiguous endpoints are rejected. This conservative policy can fragment a character across chapters and exact homonyms can still collide. Quotes and descriptions require review for meaning and direction.

Entity mentions seed scoped paths up to `GRAPH_HOPS=2`. Paths between named entities come first, followed by neighbors, direct mentions and semantically ranked community reports. Traversal can follow a directed assertion either way, retaining its original direction. Each report references entities, edges and original passages. Sparse extractions can leave communities disconnected.

### Routing and providers

[Strategy selection](src/hp_rag/routing.py) keeps hybrid retrieval for factual searches. Wording about summaries, comparison and development can add RAPTOR. Relationship, entity and connection cues can add GraphRAG. Both can apply. This is a deterministic English heuristic on the resolved question and each subquery. `STRATEGY=enabled` forces the enabled branches for controlled comparisons. Each auxiliary branch contributes up to `AUXILIARY_K=8` distinct children. A second rank fusion sums `1 / (60 + rank)` per child within each query. Native dense, sparse and ColBERT ranks are fused inside Qdrant first. Matching branches and origin IDs stay on anchors. Only original text goes through cross-encoder reranking and into cited evidence. There is no HyDE or speculative expansion.

The [provider dispatcher](src/hp_rag/providers.py) accepts JSON in `TASK_PROVIDERS`, for example `{"analysis":"qwen","answer":"ollama"}`. Supported keys are `analysis`, `rewrite`, `decompose`, `routing`, `enrichment`, `raptor`, `extraction`, `community`, `answer` and `evaluation`. By default one analysis covers transformations and filters. Explicit overrides add a separate step when applicable. `ENRICHMENT=true` adds a cached passage synopsis for auxiliary indexing only. Task profiles for index generation must match when reading that index.

`LOCAL_TEMPERATURE=0`, `LOCAL_THINK=false`, `LOCAL_TIMEOUT=180` seconds, `LOCAL_RETRIES=1`, `LOCAL_CONCURRENCY=1` and `KEEP_ALIVE=10m` control Ollama requests. Thinking, if supported, is reserved for answers. `OUTPUT_TOKENS`, `CONTEXT_WINDOW`, `SECONDS`, `HOPS` and `RETRIES` control generation and workflow budgets. Local chat and query accept `--stream-draft` to emit provisional structured output to stderr. Drafts can be rejected. Consume only final stdout JSON as verified output.

### Python interface

~~~python
from hp_rag.api import open_assistant
from hp_rag.config import Settings

with open_assistant(Settings(llm_provider="qwen", offline=True)) as app:
    result = app.ask("Where did the Dursleys live in book 1?", include_evidence=True)
    print(result["answer"], result["sources"])
    follow_up = app.ask("Who lived with them?", thread=result["thread"])
~~~

## Performance on a 6 GB GPU

Choose **Settings → Performance**, set `PERFORMANCE_PROFILE` or put `--profile balanced` before a CLI command. The POST body accepts an optional `performance_profile`. Retrieval strategy and performance are independent.

| Profile | Behavior |
| --- | --- |
| `accuracy` | Default. Score the entire candidate pool and assess evidence before generation. |
| `balanced` | Start with 15 pairs for a simple query or 20 for a relationship cue. Expand on uncertainty. |
| `fast` | Start at 10 for simple queries. For confident direct answers with complete query coverage, let generation assess sufficiency and still verify new answers. |
| `benchmark` | Full scoring with persistent interactive and BGE vector caches bypassed. Provider-specific cloud caches remain separate. |

Balanced and Fast are experimental. The initial pool includes the best candidate from each contributing branch. Default expansion thresholds require a normalized top score of 0.75 and a lead of 0.04 over second place. These scores are uncalibrated. Expansion proceeds through larger pools up to all candidates. Broad, multi-query, multi-book and corrective searches score all candidates. Simple “Who taught…” and ownership questions try hybrid first in automatic mode. A corrective search can bring GraphRAG back in. New drafts require valid citations and independent verification. Adaptive local planning and verification caps retry with the original budget on output exhaustion.

**Reading the timings.** Search lists completed live searches. Selected lists branches that contributed to reranked passages. Cited lists the origins of anchors in cited evidence windows. A passage may have multiple origins. On a cache hit a branch can appear under Cited without running again. The API and CLI return a `performance` object with pair counts, cache hits, actual BGE precision and placement when computed, batch size, memory samples, queue wait, Ollama loading, prompt and decoding time. Timers overlap. BGE compute includes any model loading inside the call. Auxiliary lookup time includes lazy snapshot loading. Memory samples do not measure peak allocation.

**Memory policy.** Keep process isolation, `GPU_POLICY=exclusive` and `RELEASE_MODELS=true` for the initial runs. CUDA FP16 changes the precision of the existing BGE weights. It requires a CUDA build of PyTorch, a CUDA device for that adapter and `EMBED_FP16=true` or `RERANK_FP16=true`. The base ingestion and index CLI keep FP32. Begin with `RERANK_BATCH=2`. The [resource manager](src/hp_rag/performance.py) checks free VRAM with estimated headroom, halves failing CUDA batches and permits CPU FP32 fallback only when configured. `GPU_POLICY=shared` and `WARM_WORKER=true` allow experimental residency and web process reuse. Low RAM or Windows commit headroom triggers release. Shared mode may exhaust 6 GB. Leave it off until measured. No smaller model was substituted.

**Reuse and privacy.** The default local interactive cache stores private analysis, search results, contexts, assessments and verified answers in `data/interactive.sqlite`. The namespace includes the build, snapshot IDs, local model identities, settings, question and retained history. Pair scores use the exact query and passage, model revision, length and execution precision/device. FP16 embeddings have separate vector keys and skip persistent search-result reuse. `CACHE_LIMIT` bounds the record count. Set `PERSISTENT_CACHE=false` to disable the interactive database and `COLD_VECTORS=true` to bypass the independent vector cache. Protect these files like the corpus. Deleting browser history does not erase them.

**Scheduling and resume.** Updated local processes sharing `ROOT` coordinate via `workloads.sqlite`. Interactive work goes first, evaluation second and indexing third. Work already in progress finishes before the next grant. Older processes and unrelated applications do not participate. A full RAPTOR snapshot can supply the original leaves for `python scripts/resume_graph.py` with Ollama running and Qdrant stopped. Run only one writer. The default graph prompt and checkpoint identity are unchanged. `COMPACT_EXTRACTION=true` is an isolated experiment using integer endpoints and the existing provenance checks. It needs separate extraction checkpoints and matching reader settings.

### Validation and comparison

The full RAPTOR build published 7,530 leaves and 2,502 nodes in 10,677 seconds. Both indexes are published. See the Phase 34 comparison below for full-corpus results. The historical pilot below predates these changes.

After both snapshots publish, use Qdrant, Ollama and the CUDA environment for the following offline comparisons. The [matrix script](scripts/profile_matrix.py) prints its plan unless given `--run`. Each case uses a fresh process. It disables CPU fallback and score sharing. B is hybrid, C adds RAPTOR, D adds GraphRAG, E adds both and F uses automatic routing. The matrix also accepts `encoder`, `batch1`, `batch4` and `shared` cases. For a separate warm-vector experiment, run the same case twice with `--warm-vectors` and inspect hit counts.

~~~powershell
.\.venv-gpu\Scripts\python.exe scripts/profile_matrix.py --arms B C D E F --ids 1 18 19
.\.venv-gpu\Scripts\python.exe scripts/profile_matrix.py --run --cases baseline half balanced fast --arms B C D E F --split dev
.\.venv-gpu\Scripts\python.exe scripts/profile_matrix.py --run --cases baseline half balanced fast --arms B C D E F --split test
python scripts/performance_gate.py "data/runs/<baseline-folder>" "data/runs/<candidate-folder>"
~~~

The [comparison gate](scripts/performance_gate.py) checks matched IDs and manifests, independent scores and cold vectors. Targets are 70% lower median wall time, 80% lower median reranking time, at most one percentage point of recall loss and no decline in mean citation, abstention, filter or domain metrics. These are goals. Review changed answers and citations before promoting a profile. The small curated set cannot establish one-point statistical equivalence.

Run `python scripts/prepare_stress.py` to generate a private `data/runs/stress-100.json` for the matrix's `--dataset` option. It combines 19 curated questions with 81 automatically labeled dialogue attribution probes across seven books. The latter emphasize exact wording and scope. Check `by_group.json` separately. Only curated examples count toward the gate.

## Storage optimization and evaluation (phases 15–23)

The published FP32 collection stays in place. The default settings are `VECTOR_STORAGE=fp32` and `COLBERT_POOL=0`. GPU inference precision and storage precision can change independently. No migration or cleanup runs on app startup.

### Measure storage first

Open **Settings → Local storage** or run `hp-rag storage`. The read-only `GET /api/storage` endpoint returns logical file sizes, disk space available on the data drive, available RAM, cache limits and the configured retrieval options. The dashboard refreshes every 30 seconds while Settings is open. Set `QDRANT_STORAGE` to the local collections directory when using a different server layout. Missing local collections have no measured size. Totals cover tracked local paths and exclude external services, virtual environments and Ollama weights.

The original Qdrant directory measured 10.71 GiB, including about 9.79 GiB under ColBERT paths. FP16 halves the raw bytes per floating-point value. Indexes, payloads, write-ahead logs and allocation overhead also contribute to disk usage. **Adding candidate collections temporarily increases total usage.** No disk savings or accuracy improvements have been measured on the full corpus yet.

### Copy and check FP16 candidates (15–16)

Wait until indexing is complete. With Qdrant 1.17.0 running, preview the source and target first. Each variant is independent. Start with `colbert16` to isolate the largest component.

~~~powershell
hp-rag migrate colbert16
hp-rag migrate fp16
~~~

To create or resume a candidate, add `--apply` to its command. This only copies existing points. The [migration](src/hp_rag/migration.py) validates source coverage, refuses aliased or unrelated targets, skips existing point IDs on resume, then reads back and compares every payload, sparse vector, dense vector and token matrix. Mismatches stop the copy. The verification receipt in `data/migrations` records structural completion. Answer quality still requires a separate comparison.

| Setting | Dense | ColBERT | Sparse | Physical collection |
| --- | --- | --- | --- | --- |
| `fp32` | FP32 | FP32 | FP32 | Published build |
| `colbert16` | FP32 | FP16 | FP32 | Build with suffix `__colbert16` |
| `fp16` | FP16 | FP16 | FP32 | Build with suffix `__fp16` |

Search can select a verified candidate by physical name. Parent records, RAPTOR and GraphRAG keep the original build identity. The migration and benchmark commands never switch the published alias or remove a collection. Treat verified candidates as immutable. A fresh verification is required after any external changes.

### Indexing, caches and shortlist retrieval (17–19)

Semantic chunking and auxiliary summary embedding now request only dense BGE output. Document ingestion still computes all three representations and relies on chapter checkpoints instead of creating disposable full-vector files. Query embeddings use `data/vectors/queries`. The new cache evicts the least recently used arrays when writes exceed `QUERY_CACHE_MB` (256 MiB). Legacy files directly under `data/vectors` are left in place until explicit maintenance.

Interactive caching uses separate logical budgets of `SCORE_CACHE_MB=256` and `RESULT_CACHE_MB=128` plus the shared `CACHE_LIMIT` entry count. A zero budget disables that category. SQLite may retain free pages for later writes. The database file can exceed the logical budgets.

The optional `COLBERT_POOL=100` or `200` mode uses one nested Qdrant query. Dense and sparse results are fused by reciprocal rank under the original scope. ColBERT MaxSim scores only the shortlist and returns up to 30 passages. The cross-encoder and citation checks still run. The inspector shows MaxSim scores for this mode. A passage that only ColBERT can find could be lost. Keep full retrieval as the baseline.

### Maintenance and recovery (20–22)

New auxiliary writes use lossless compression when smaller, controlled by `COMPRESS_AUXILIARY`. Readers accept both compressed and original JSON records. Checksums and snapshot IDs cover the original JSON. The running pre-upgrade indexer can finish with its original format. Wait for all older readers and writers to finish before compacting. Preview maintenance with the services idle.

~~~powershell
hp-rag maintain vectors
hp-rag maintain auxiliary
hp-rag maintain threads
~~~

Each command requires `--apply` to change files. The vectors operation removes only legacy hash-named NPZ cache files directly under the vector folder. It leaves query arrays and index checkpoints alone. Auxiliary maintenance checks every record and compresses eligible snapshots and work without discarding checkpoints. Thread maintenance keeps the latest `RETAIN_CHECKPOINTS=20` graph checkpoints per thread and namespace, including the latest conversation state. Older replay points and their pending writes are pruned. A checkpoint represents a graph step, so this number differs from a turn count.

Both database operations create an integrity-checked SQLite backup under `data/backups` before changes and run VACUUM afterward. Allow space for the backup and temporary database. For recovery, stop all users of the database, preserve the current database and its WAL/SHM files together, then restore the backup under the original database filename. Backups remain private and consume space until archived.

### Paired comparison (23)

The [storage matrix](scripts/storage_matrix.py) previews commands by default. Use the CPU environment with local Qwen, cached model weights and a stable Qdrant server. Wait for the candidate collection to finish optimizing. To test only the shortlist, use `--variants fp32`. The following runs require both candidate copies. Include arms C through F only after the needed auxiliary snapshots have published.

~~~powershell
python scripts/storage_matrix.py --variants fp32 colbert16 fp16 --pools 0 100 200
python scripts/storage_matrix.py --run --split dev --arms B
python scripts/storage_matrix.py --run --split test --arms B C D E F
~~~

Each comparison holds the model and non-storage settings fixed, bypasses query caches and starts from FP32 full search. Check the private `storage-comparison.json` in each candidate run for collection bytes, native query time, median turn and reranking latency, quality deltas and IDs of changed answers or citations. Native time sums Qdrant calls per turn, so concurrent calls may overlap. The command exits unsuccessfully on quality regressions. The original 70% and 80% latency targets apply to the whole optimization program. The storage comparison reports latency separately. Review changed evidence and answers manually before selecting a candidate. Returning to `VECTOR_STORAGE=fp32` and `COLBERT_POOL=0` restores the original search path.

## Character answers and evaluation (phases 24–33)

GraphRAG published on December 21, 2026 at 22:25 local time. Both full snapshots passed the reader’s integrity checks and source validation for the same 7,530 passage IDs across 199 chapters. RAPTOR has 2,502 tree nodes. GraphRAG has 174 community reports, 9,507 entity records and 269 accepted edges involving 429 entity records. The graph builder rejected 9,562 unsupported or ambiguous records. These counts include separate name variants.

The opening-passage audit matched all six labeled entities and two of four labeled relationships. Both returned links were correct. This single passage cannot establish corpus-wide recall. The published graph contains separate Sirius and Sirius Black records and lacks a direct Harry–Sirius relationship.

During this build Ollama upgraded from 0.40.22 to 0.40.25. For `qwen3.5:4b-q4_K_M` only, the newer runtime can read the older RAPTOR snapshot and reuse graph extractions when all other signature fields match, including the exact model digest. Current records take precedence. Reused extractions retain their original keys and the published graph records their previous runtime and count. Community reports use the current runtime. A mixed-runtime run may differ from a clean rebuild.

For a question like “Who is Sirius Black and how did he affect the story?”, the planner can search separately for identity and consequences. It checks book and chapter restrictions against the user’s words. Broad automatic searches can request RAPTOR when enabled. The reranker favors coverage across relevant books, and compact evidence windows retain original source offsets.

With `VERIFY_CLAIMS=true`, eligible local character answers propose up to four statements. Each needs an in-scope passage, a matching quote and a model support check that considers reports and conflicting evidence. If only some question parts pass, the answer identifies itself as incomplete. Unsupported drafts can be retried. The same local model can still misread a passage, so check citations and attribution manually.

After publication, start the original Qdrant server and Ollama. Preview the runs from the project root, then use `--run` to execute them serially.

```powershell
.\.venv\Scripts\python.exe scripts/character_matrix.py
.\.venv\Scripts\python.exe scripts/character_matrix.py --split dev --run
.\.venv\Scripts\python.exe scripts/character_matrix.py --split test --run
```

The [character set](evaluation/characters.json) has four development and four held-out questions. The runner pairs whole-answer verification with claim verification across hybrid (B), hybrid plus RAPTOR (C), hybrid plus GraphRAG (D), both (E) and automatic routing (F). Append `--answer-model qwen3-vl:4b-instruct-q4_K_M` to include an installed candidate for answer generation and verification. Planning stays on Qwen. The comparison holds BGE on CPU and storage on FP32 to isolate the answer changes. It does not measure FP16 web latency.

Compare each run’s `summary.json` and `results.jsonl` under `data/runs`. Review latency percentiles, citation completeness, partial answers and abstentions together. `verified_complete` reflects internal checks only. Score factual accuracy against the references and passages before selecting a model. The full character comparison is pending.

## Interactive Qwen 3.5 9B on Colab

Open the [T4 notebook](notebooks/qwen_colab.ipynb) in Colab and select a GPU runtime. Run the setup cells through the clock demo once per session. They fetch the official weights, install bitsandbytes, load Qwen in NF4 with FP16 computation and define search and generation. Choose A or B below. No API key or Drive mount is needed.

### A. Local search and Colab generation

**No files needed.** Start the local dashboard with the command below and open [Free Colab](http://127.0.0.1:8792/).

~~~powershell
.\.venv-gpu\Scripts\python.exe scripts/fp16_web.py --colab --port 8792
~~~

Run the notebook setup and the section A paste cell once per GPU session. Ask a self-contained question in Free Colab mode. The PC retrieves passages without generating an answer or using a paid API. Keep the page focused until **Copied for Colab** appears. If you see **Ready for Colab**, click **Copy for Colab**. Click **Paste to generate** in the notebook and press Ctrl+V. Repeat for each question without rerunning the cell. Each paste sends the question and up to eight excerpts to Colab. Clipboard history may retain them. The answer appears in Colab and is not added to website history.

The optional file fallback is disabled by default. To use it, enable `use_files` in section A.

For an existing dashboard question, click **Colab JSON** under the reply once context is ready. This also works after a generation timeout and in saved conversations with context. It saves the original question and up to eight excerpts on your computer, alternating between books. It excludes chat history, credentials and traces. Use self-contained questions. The export does not stop an active request or send anything to Google.

Review the file and run the upload cell in section A. Select one or more exports to process them sequentially. The notebook checks citation labels and warns about truncated drafts. Check factual support yourself. The local verifier does not run here. For opening settings, use numeric book IDs and include the start of each first chapter. The notebook checks that these openings are present.

To skip local generation and Gemini calls altogether, use the retrieval-only command below. It requires the local CUDA models and the published Qdrant index.

From the project root in PowerShell, run the following commands.

~~~powershell
powershell.exe -NoProfile -File scripts/start-local.ps1 -ReuseExisting
.\.venv-gpu\Scripts\python.exe scripts/colab_evidence.py "Who is Gilderoy Lockhart, how did he become famous, what was the truth behind his accomplishments, and what ultimately happened to him?" --both --part "Who is Gilderoy Lockhart?" --part "How did Gilderoy Lockhart become famous?" --part "What was the truth behind Gilderoy Lockhart's accomplishments?" --part "What ultimately happened to Gilderoy Lockhart?"
~~~

For a simple question, pass only the quoted question. Hybrid is the default. Add `--both` for RAPTOR and GraphRAG as well. That mode uses local Ollama metadata for index compatibility without generating locally. Optional `--part` searches replace the single search, with up to four parts. Use `--book 2` to restrict all searches to one book.

Review the export under `data/colab` and select it in section A. The model allows 7,680 prompt tokens and 256 generated tokens. Timing covers generation and decoding, excluding setup, search and transfer. Notebook outputs may persist.

### B. Run search and generation in Colab

Skip A. In section B, enable `upload_books` only if you intend to transfer the selected texts to Google. Select the desired `data/corpus/book-N.txt` files together. The notebook parses chapter headings, builds an in-memory SQLite FTS5 index and uses BM25 keyword search or explicit opening paragraphs. Edit and rerun the question cell. No local server, GPU or Ollama process is required after upload. A new session requires setup and another upload. Keep the notebook private and never select the project folder, databases or `.env`.

This lightweight mode differs from the desktop pipeline. It omits BGE retrieval, reranking, RAPTOR, GraphRAG, conversation state and claim verification. Porting those stages would require compatible model environments and rebuilding or transferring the indexes. The desktop model extras pin Transformers 4.51.3, so keep them separate from the notebook's Qwen runtime.

Free Colab is an interactive option. [Google's Colab FAQ](https://research.google.com/colaboratory/faq.html) describes GPU availability, session expiry and restrictions on distributed workers and replacing the notebook interface with a web UI. The dashboard keeps its configured provider and does not automatically fail over.

## Phase 36 comparison with Phase 35

Phase 36 did not meet the accuracy or latency goals. Across the same 165 turns, fully correct responses stayed at 76 (46.1%), partial responses fell from 8 to 1, incorrect answers rose from 12 to 13 and abstentions rose from 69 to 75. Correct handling of unanswerable prompts counts as correct. The new Lockhart question adds five partial answers outside the paired comparison.

The local character pipeline now preserves full child passages for multi-part prompts, reserves auxiliary and semantic hits during reranking, checks negation around quotes, retries missing parts against held-back candidates, tracks coverage by part, ranks scenes using general biographical cues, orders checked facts and identifies gaps, corrects likely spelling errors using repeated names in the edition, and limits prompt size and repeated verification work. This is experimental. Some broad questions still bypass the multi-part path. Even verified statements can misidentify speakers or present accusations as facts.

| Configuration | Correct / 33 both phases | Mean seconds 35 → 36 | P95 seconds 36 | Average GPU % 35 → 36 | Lockhart seconds |
|---|---:|---:|---:|---:|---:|
| Hybrid | 16 | 53.0 → 72.4 | 127.4 | 19.0 → 15.6 | 99.0 |
| Hybrid + RAPTOR | 15 | 51.8 → 79.7 | 193.2 | 18.4 → 14.0 | 94.6 |
| Hybrid + GraphRAG | 15 | 53.2 → 75.4 | 138.1 | 19.2 → 14.3 | 85.6 |
| Hybrid + both | 15 | 53.1 → 73.9 | 141.3 | 18.7 → 14.6 | 91.5 |
| Automatic | 15 | 55.9 → 74.3 | 135.4 | 17.8 → 14.3 | 92.1 |

The [Lockhart case](evaluation/lockhart.json) is a development regression based on a known failure. All five answers identified the backfire and memory loss. None adequately explained his teaching role, fame and fraud. The combined configuration searched all three branches and cited evidence found by Hybrid and RAPTOR. Sirius profile 203 incorrectly attributed adoption or treated alleged murderous intent as established. Review is manual against the same references, carrying forward prior ratings for identical answers.

Mean paired latency rose from 53.4 to 75.1 seconds. BGE embedding load and compute together rose from 14.1 to 25.0 seconds and reranking load and compute from 8.1 to 13.9. Qwen load rose from 13.8 to 14.1. Timers can overlap. The two runs were separate and do not isolate the cause of the slowdown. Peak system RAM reached 99.9–100% in both runs. Peak GPU memory fell from 4,164–4,173 to 4,066 MiB. Three subsecond turns fell between hardware samples.

Run `python scripts/phase34.py --label phase36` from the GPU environment. The label selects the suite and output name. The 30 manifests and model events confirm offline Qwen 3.5 4B Q4_K_M only, with FP16 BGE and the existing FP32 collection. The 25 shared blocks matched the baseline dataset hashes, question IDs and model identity. There were no execution errors. Find the local review, ratings, hardware samples, comparison and `phase35-vs-36.csv` in `data/runs/phase36-20261222-133119`. Regenerate summaries with `python scripts/phase34_report.py data/runs/phase36-20261222-133119 --ratings data/runs/phase36-20261222-133119/ratings.csv`.

## Phase 35 comparison with Phase 34

The December 22 rerun used the same 33 questions, splits, model identity, collection and FP16 settings as Phase 34. Each arm ran once per question. The local [model screen](scripts/evidence_probe.py) used six development questions with the same supporting passages. Qwen 3.5 4B passed four internal citation and verification checks, Qwen3-VL 4B passed three, and Llama 3.2 passed none. These are model self-checks. The full benchmark uses manual review against the references.

| Configuration | Correct out of 33, before → after | Mean seconds, before → after | Mean seconds on the original 21 searches, before → after | Average GPU, before → after | Peak VRAM MiB, before → after |
|---|---:|---:|---:|---:|---:|
| Hybrid | 13 → 16 | 36.0 → 53.0 | 53.7 → 58.8 | 21.7% → 19.0% | 4152 → 4164 |
| Hybrid + RAPTOR | 13 → 15 | 37.7 → 51.8 | 56.4 → 56.4 | 21.5% → 18.4% | 4152 → 4164 |
| Hybrid + GraphRAG | 13 → 15 | 37.6 → 53.2 | 56.2 → 57.5 | 22.4% → 19.2% | 4139 → 4164 |
| Hybrid + both | 13 → 15 | 39.1 → 53.1 | 58.6 → 58.7 | 20.8% → 18.7% | 4147 → 4164 |
| Automatic | 13 → 15 | 38.3 → 55.9 | 57.3 → 59.7 | 20.5% → 17.8% | 4147 → 4173 |

The literal fallback reduced unnecessary clarification from nine to zero per arm. Searches increased from 21 to 30. Top-five reference recall increased from 30.4% to 53.0% in every arm. Hybrid answered 11 of 28 answerable questions fully, up from eight. Other arms reached ten. Five appropriate non-answer or conversational responses also count toward each overall score. System RAM still peaked at 99.9–100% despite earlier encoder release and stateless evaluation. Runs include model loading, and the rerun includes nine more searches per arm. These timings do not isolate the effect of a single change.

The graph lookup expands unique first-name candidates without merging records and ranks original scenes by query overlap. The published graph remains unchanged. Broader family cues apply to future extraction. The lexical supplement adds scoped BM25 and opening passages to hybrid retrieval. For a new corpus, rebuild it with `python scripts/build_lexical.py` once Qdrant is ready. Without a matching local .fts file the original retrieval path still runs.

Use `python scripts/phase34.py --label phase35` in the GPU environment. The label names the output folder, it does not switch code versions. The frozen Phase 34 baseline is in `data/runs/phase34-combined`. The scored rerun, sample log, per-turn review and comparison CSV are in `data/runs/phase35-20261222-103416`. The two pilot blocks are excluded. The generator `scripts/phase34_report.py` accepts the run folder and `--ratings` CSV. Keep the original CSVs for reproducibility.

Remaining failures include omitted Hogsmeade permission, two book-opening regressions, and an inaccurate account of Pettigrew’s fake death. The biography under hybrid and hybrid plus RAPTOR presented an accusation as a fact. A subsequent dialogue check was added separately. Scores above retain the original errors.

## Phase 34 paired retrieval benchmark

On December 21–22, 2026, five configurations returned identical answer text on all 33 questions. Each scored **13/33 fully correct (39.4%)** under manual review. Five successes were appropriate responses to an ambiguous question, an unrelated question, a greeting and two unsupported requests. On the 28 answerable questions, 8 were fully correct (28.6%), 2 partial, 1 incorrect and 17 unanswered. Nine unnecessary clarification requests stopped before retrieval. Eight other answerable questions ended in abstention after search.

| Configuration | Mean, all 33 | Mean, 21 searches | p95, all | Mean GPU | Peak VRAM | Peak system RAM | Reference recall@30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid | 36.0 s | 53.7 s | 87.6 s | 21.7% | 4,152 MiB | 14,021 MiB | 37.5% |
| Hybrid + RAPTOR | 37.7 s | 56.4 s | 98.4 s | 21.5% | 4,152 MiB | 14,014 MiB | 35.7% |
| Hybrid + GraphRAG | 37.6 s | 56.2 s | 97.4 s | 22.4% | 4,139 MiB | 14,018 MiB | 35.1% |
| Hybrid + both | 39.1 s | 58.6 s | 102.7 s | 20.8% | 4,147 MiB | 14,015 MiB | 33.3% |
| Automatic | 38.3 s | 57.3 s | 96.8 s | 20.5% | 4,147 MiB | 14,019 MiB | 35.7% |

All seven [Sirius tests](evaluation/sirius.json) had the same outcome across arms. Identity and declining to invent a childhood meal passed. Relationship significance and the biography were partial. Betrayal, character development and the Secret Keeper decision triggered unnecessary clarification. The correct godfather citation came from book 5 chapter 24, outside the labeled passage in book 3. Reference overlap therefore understates some valid citations. All arms had 30.4% reference recall after reranking at five. The next priority is to inspect query validation and the evidence rejected after search.

The [runner](scripts/phase34.py) uses offline Qwen 3.5 4B Q4_K_M, CUDA FP16 BGE, FP32 Qdrant storage and the benchmark profile on an RTX 4050 Laptop GPU. It runs the 19 edition questions, eight character questions and six additional Sirius prompts, counting the shared identity question once. Automatic routing used hybrid alone 10 times, RAPTOR only alongside hybrid 3 times, GraphRAG alongside hybrid 4 times and all three 4 times. The other 12 requests bypassed retrieval.

Each turn was timed once, including in-turn model loads but excluding process startup. The interrupted last two test blocks were rerun separately. All 165 distinct turns completed. Hardware was sampled approximately once a second within turn boundaries. One short hybrid clarification had no sample. GPU peaks hit 100% and machine-wide RAM peaks hit 99.9% for all arms. Small timing differences may reflect memory pressure or execution order. Raw results and [report generator](scripts/phase34_report.py) inputs are local under `data/runs/phase34-combined`. Alternative answer models and storage precisions were held out of this comparison.

### Hybrid and RAPTOR spot check on December 21

Two fresh local web conversations used the Accuracy profile, Qwen 3.5 4B Q4_K_M, CUDA FP16 BGE embedding and reranking, and original FP32 storage. GraphRAG was paused. The character search adds a relationship query when scope permits and reserves places for direct introductions. Separate drafts can address identity and other requested topics. The verifier checks relationship words against the cited scene.

| Question | Server time | Manual review |
| --- | ---: | --- |
| Who is Sirius Black? | 49.0 s | Correctly identified Harry’s godfather with direct support in Book 5, chapter 24. |
| Sirius Black’s background and impact throughout the series | 72.4 s | Partial. The answer included an unresolved accusation and Harry’s plan to live with Sirius, but omitted the outcome and wider consequences. |

The second turn initially marked itself complete. A subsequent coverage check flags single-book support for series-wide impact and reports alone for biographical background. The timing above predates that check. These are individual observations. Repeat both questions with the published graph and inspect each citation before drawing conclusions about accuracy or speed.

## Local evaluation

The baseline suite passed 42 tests with four integration skips. The verified original index contained 7,530 children across 199 sections. No generic Ollama adapter, auxiliary index or separate enrichment step existed in the inspected baseline.

The upgraded suite passed **57 tests** in 47.68 seconds with a separate loopback Qdrant 1.17.0 server, pinned real BGE weights, CPU batch two and indexing paused. Two SWIG deprecation warnings remained. Ruff passed. Gemini and OpenAI adapters were tested with mocks. The generic Ollama profile also generated text live with `smollm:135m`. An earlier concurrent run encountered a native Windows access violation loading the reranker. The real-model tests now release the encoder first.

On Windows 11, driver 610.91, Ollama 0.40.22 and RTX 4050 Laptop GPU, `qwen3.5:4b-q4_K_M` (digest prefix `d8b0f5e9760c`) reported 100% GPU at 4,096 tokens. Ollama reported 3,140,495,604 bytes resident on GPU. Total GPU use rose from 168 to 3,909 MiB and one utilization sample reached 100%. Available RAM was about 2.8 GiB out of 13.7 GiB. The streamed instruction probe took 25.62 s cold, the summary 10.68 s and the JSON entity probe 0.43 s. Generation rates were 39.4, 48.6 and 53.5 tokens/s respectively. These were individual runs.

The 14-child pilot produced five RAPTOR nodes on two levels. The revised tree build took 67.15 s excluding source export. The graph contained 49 entity records, two supported edges and two reports. Rebuilding the graph from the 14 extraction checkpoints took 34.21 s including report generation and embedding. A fully cached rerun reused 10 tree and 18 graph checkpoints. Manual inspection of the opening child confirmed six of six returned entity names and types and both accepted relationships, including the sister relationship and employment at Grunnings. This spot check measures precision on one passage. Extraction recall for the corpus is unknown. Initial prompts invented a name in a summary and failed to produce usable links. The revised pipeline checks names and reconstructs literal source quotes, but still misses links.

For a reproducible spot check, set `$env:INDEX_SAMPLE = '2'` and run `python scripts/audit-graph.py`. The [opening-passage labels](evaluation/opening.json) were assembled after inspecting the pilot. All six labeled name/type pairs matched. Both returned relationships matched, but two of the four labeled relationships were missing, giving 100% precision and 50% recall against that small selection. Both omissions were links between Dudley and his parents. These are diagnostic labels, not a held-out test.

Reproduce the paired pilot with the same settings in a fresh PowerShell session.

~~~powershell
$env:INDEX_SAMPLE = '2'
$env:RETRIES = '0'
$env:BATCH = '4'
$env:SECONDS = '600'
hp-rag --provider qwen --offline benchmark evaluation/edition.json --ids 1 18 19 --experiments B C D E --share-scores
~~~

| Run | Retrieval | Recall@30 | MRR@30 | nDCG@30 | Recall@5 after reranking | Mean seconds |
|---|---|---:|---:|---:|---:|---:|
| B | Hybrid | 1.00 | 0.733 | 0.796 | 1.00 | 69.23 |
| C | Hybrid + RAPTOR | 1.00 | 1.000 | 1.000 | 1.00 | 6.83 |
| D | Hybrid + GraphRAG | 1.00 | 1.000 | 1.000 | 1.00 | 6.07 |
| E | Hybrid + both | 1.00 | 0.833 | 0.877 | 1.00 | 6.78 |

All four local configurations used the same three dev questions about book 1. They shared exact cross-encoder pair scores and cached embeddings. Run B paid the first-pass cost, so **latencies are not comparable**. Mean Python CPU seconds were 182.68, 0.21, 0.17 and 0.18, with mean post-query RSS of 581, 398, 312 and 190 MiB respectively. These exclude server processes and peak model loading. The 12 runs made 48 structured local requests, all successfully validated. Answer calls averaged 0.57 s to first content and 41.3 output tokens/s. No paid APIs were called.

Reranked MRR@5 was 0.611 and nDCG@5 was 0.710 across all arms. The same three answers appeared in every arm. Manual comparison to the edition references and original cited passages found all three relevant and correct on the requested facts, with no unsupported answer identified. This small manual check cannot establish a general hallucination rate. Mean citation precision against labeled spans was 0.833 because the summary included a second citation outside its narrow gold span. At least half of a gold span must overlap a retrieved passage for a hit. **No downstream advantage was demonstrated.** Opening-scene selection and only three distinct questions limit any inference about broader themes or multi-hop reasoning.

For full comparison use `INDEX_SAMPLE=0` after both indexes publish, remove the pilot overrides and run `hp-rag --offline benchmark evaluation/edition.json --split dev` and repeat with `--split test`. The edition file includes 19 questions covering factual, relationship, follow-up, multi-hop, comparative, thematic, summary and negative cases. Run A requires explicit selection of a cloud provider, credentials, online mode and `--experiments A`. It was not run. The existing optional `evaluate` command uses RAGAS with the evaluation provider. Prefer independent review and edition labels when judging the generating model. Private manifests, event timings, answers and metrics live under `data/runs`. Run `python -m pytest -q` and `python -m ruff check src tests scripts` in the test environment. For live tests set `HP_REAL_MODELS=1` and point `HP_TEST_SERVER` to a separate empty Qdrant 1.17.0 instance.

## Troubleshooting

| Symptom | What to do |
|---|---|
| PowerShell says `hp-rag` is unrecognized | Activate the virtual environment in this PowerShell window with `. .\.venv\Scripts\Activate.ps1`, or use `.\.venv\Scripts\hp-rag.exe` directly. If that file is missing, reinstall the project in the virtual environment as described in step 1. |
| Qdrant is unreachable | Start your container or native server and check `QDRANT_URL` in `.env`. If startup reports a port conflict, check what is listening on port 6333. |
| Native Qdrant fails to create a collection with Windows error 3 | Try the Docker setup or use a shorter checkout path for the native server's data directory. |
| The index is missing or incomplete | Run `hp-rag status` to check chapter progress. With Qdrant running, use `hp-rag inspect` to verify the published passages against the corpus. |
| Replies take a long time | Inspect stage timings. Releasing BGE saves memory but adds load time. Reduce batch size if paging, or increase `SECONDS` for slow CPU turns. |
| Ollama fails or reports partial GPU | Check `ollama list`, `ollama ps` and other GPU workloads. Keep BGE on CPU and use the 4,096-token cap. |
| No compatible auxiliary snapshot | Match sample, model, server and build settings. Resume indexing or explicitly disable the affected branch. |
| Prompt too large | Narrow the question or start a new thread. A smaller output reserve can help if the answer will fit. |
| PyTorch access violation under memory pressure | Avoid running real-model tests concurrently with indexing. Release the encoder before reranking and use separate test processes with `BATCH=2`. |
| The API returns HTTP 401, 403 or a quota error | Check the selected provider's key, model access and account quota. Check the local `RPM` and `DAILY_LIMIT` settings if the account has quota available. |

## Future work

Inspect independent source labels for multi-hop and thematic questions. Review alias fragmentation and missed links before relying on graph coverage.

For a future speech interface, connect transcription to the [composer](web/src/Conversation.tsx) and submit the transcript through [the same text client](web/src/chat.ts) with the existing conversation UUID. An external client can use the HTTP stream or `open_assistant().ask` inside its context manager. Synthesize only the final response after checking the result and its evidence status. Keep interruption and audio playback controls separate from retrieval. This release has no microphone, recognition, synthesis or speech-service integration.
