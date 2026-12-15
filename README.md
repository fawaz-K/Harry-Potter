# Harry Potter Advanced RAG Assistant

Ask a question about the seven Harry Potter novels, follow up in the same conversation, and check the book and chapter behind each answer. The assistant finds passages in a local index, sends the selected excerpts to Gemini or OpenAI, and checks the answer against the cited text.

[First-time setup](#first-time-setup) · [Run the assistant](#run-the-assistant) · [Use the chat](#use-the-chat) · [How the pipeline works](#how-the-pipeline-works) · [Troubleshooting](#troubleshooting)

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

Open `.env` and choose one of the following configurations. Keep your real key in this private file. During chat, the selected provider receives questions, relevant conversation context and retrieved book excerpts. Embeddings, reranking and the index run locally with either provider.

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

The launcher prints the GPU model it uses and loads both BGE models from disk. CPU and GPU chat both use the published index and the configured API provider. A turn with `Gemini requests 0` can come entirely from the Gemini response cache. Uncached follow-ups require a configured provider. If chat reports `GeminiDisabledError`, configure the provider as described in [Configure the API provider](#2-configure-the-api-provider), then restart with `.\scripts\chat-gpu.ps1 -Thread <thread-id>` using the `thread` value from the JSON reply.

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

![RAG pipeline showing how the assistant indexes the seven books, retrieves relevant passages and verifies each answer.](Pipeline.png)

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
4. **Recover the surrounding scene.** The [context builder](src/hp_rag/context.py) loads the parents, merges overlapping passages and budgets the evidence and answer within 16,384 tokens. Gemini counts tokens via its API. The OpenAI adapter estimates text tokens locally with `tiktoken`, which downloads its vocabulary on first use.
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

## Troubleshooting

| Symptom | What to do |
|---|---|
| PowerShell says `hp-rag` is unrecognized | Activate the virtual environment in this PowerShell window with `. .\.venv\Scripts\Activate.ps1`, or use `.\.venv\Scripts\hp-rag.exe` directly. If that file is missing, reinstall the project in the virtual environment as described in step 1. |
| Qdrant is unreachable | Start your container or native server and check `QDRANT_URL` in `.env`. If startup reports a port conflict, check what is listening on port 6333. |
| Native Qdrant fails to create a collection with Windows error 3 | Try the Docker setup or use a shorter checkout path for the native server's data directory. |
| The index is missing or incomplete | Run `hp-rag status` to check chapter progress. With Qdrant running, use `hp-rag inspect` to verify the published passages against the corpus. |
| Replies take a long time | Keep chat open so the models stay loaded. The terminal shows time spent on retrieval, reranking, API requests and rate-limit waits. CUDA can accelerate the local models. |
| The API returns HTTP 401, 403 or a quota error | Check the selected provider's key, model access and account quota. Check the local `RPM` and `DAILY_LIMIT` settings if the account has quota available. |

## Future work

Two additions are planned when API capacity and processing time allow.

- **GraphRAG** will link characters, places and events to help answer questions that depend on relationships across chapters. Each link will point back to supporting text.
- **RAPTOR** will organize related passages into a hierarchy of summaries to help trace themes and character development across the series. The assistant will follow those summaries back to the original passages for citations.
