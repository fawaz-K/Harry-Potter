# Harry Potter RAG

Ask questions about the seven Harry Potter novels and get answers with book and chapter citations. Every answer is checked against the passages it cites. When the evidence does not hold up, the assistant says what it could not verify.

![The dashboard before a question: chat on the left, live workflow diagram on the right](docs/dashboard.png)

The books are not included. You need your own copy.

## Features

- **Cited answers.** Each citation points to a book, chapter and character range in the source text.
- **Follow-up questions.** Each conversation thread keeps its own memory.
- **Hybrid search.** BGE-M3 search in Qdrant, followed by a cross-encoder reranker. ColBERT is optional.
- **Optional indexes.** RAPTOR summary trees and a GraphRAG entity graph help locate passages. Citations always come from the original text.
- **Live workflow.** The web dashboard shows each search and checking step as it runs.
- **Voice.** Read answers aloud, dictate a question or hold a spoken conversation.
- **Local or cloud models.** Groq, NVIDIA, Gemini, OpenAI, Ollama or a local Qwen model.

## How it works

~~~mermaid
flowchart LR
  Q[Question] --> P[Plan]
  P --> S[Hybrid search<br/>+ optional RAPTOR / graph]
  S --> R[Rerank and recover<br/>surrounding text]
  R --> G[Generate]
  G --> V{Cited passages<br/>support it?}
  V -->|yes| A[Cited answer]
  V -->|no| C[One changed search]
  C --> S
  C -->|still unsupported| N[Partial answer<br/>or abstention]
~~~

Simple questions get one search and one quote-based support check. Complex questions are split into parts, and their claims are verified together. [Pipeline details](docs/pipeline.md).

## Quick start

You need Python 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/), Node.js 22.12+ or 24, Qdrant 1.17.0 (Docker or native) and the supported omnibus PDF of the books.

The commands below are for Windows PowerShell. On macOS or Linux, activate with `source .venv/bin/activate` and copy the settings file with `cp .env.example .env`.

**1. Install**

~~~powershell
uv venv --python 3.12 .venv
. .\.venv\Scripts\Activate.ps1
uv pip install -c requirements.lock -e ".[models,web,test]"
npm --prefix web ci
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
~~~

**2. Choose a model provider** in `.env` (see [Providers](#providers)).

**3. Start Qdrant**

~~~powershell
docker run -d --name hp-rag-qdrant -p 127.0.0.1:6333:6333 -v hp-rag-qdrant-data:/qdrant/storage -e QDRANT__TELEMETRY_DISABLED=true qdrant/qdrant:v1.17.0
~~~

For a native install, put `qdrant.exe` in `.runtime/server/` and run `.\scripts\start-local.ps1`.

**4. Prepare and index the books**

Place the PDF at `data/corpus/harrypotter.pdf`, then run:

~~~powershell
hp-rag prepare data/corpus/harrypotter.pdf
hp-rag validate
hp-rag ingest
hp-rag inspect
python scripts/build_lexical.py
~~~

The first run downloads the BGE models. Indexing takes a long time and resumes per chapter if interrupted; `hp-rag status` shows progress. For other editions, see [preparing your own text](docs/operations.md#3-prepare-the-books).

**5. Run the dashboard**

~~~powershell
npm --prefix web run build
python -m uvicorn hp_rag.web:app --host 127.0.0.1 --port 8791
~~~

Open <http://127.0.0.1:8791>. The app has no sign-in and returns private excerpts, so keep it on loopback and use one worker.

## Command line and Python

~~~powershell
hp-rag query "In book 3, who teaches Harry the Patronus Charm?"
hp-rag chat --thread patronus
hp-rag --provider qwen --offline chat
~~~

Global flags (`--provider`, `--offline`, `--profile`) go before the subcommand. Replies are JSON with `answer`, `citations`, `sources` and `insufficient_evidence`.

~~~python
from hp_rag.api import open_assistant
from hp_rag.config import Settings

with open_assistant(Settings()) as app:
    result = app.ask("Where did the Dursleys live in book 1?")
    print(result["answer"], result["sources"])
    follow_up = app.ask("Who lived with them?", thread=result["thread"])
~~~

## Providers

`LLM_PROVIDER` is tried first, then each entry in `LLM_FALLBACKS` in order. The default is Groq, then NVIDIA, Gemini and local Ollama.

| Provider | Settings | Text leaves your computer |
| --- | --- | --- |
| `groq` | `GROQ_API_KEY`, `GROQ_MODEL` | Yes |
| `nvidia` | `NVIDIA_API_KEY`, `NVIDIA_MODEL` | Yes |
| `gemini` | `GEMINI_API_KEY`, `GEMINI_ENABLED=true` | Yes |
| `openai` | `OPENAI_API_KEY`, `OPENAI_MODEL` | Yes |
| `ollama` | `OLLAMA_MODEL`, `OLLAMA_URL` | No |
| `qwen` | `QWEN_MODEL`, `OLLAMA_URL` | No |

- Cloud providers receive your questions, conversation history and book passages.
- Choosing `qwen` or `ollama` as `LLM_PROVIDER` drops all cloud fallbacks.
- `OFFLINE=true` blocks every cloud call, including voice.
- Each cloud provider has a local limit of `RPM=5` and `DAILY_LIMIT=100` requests.

For the local model, install [Ollama](https://ollama.com/download) and run `.\scripts\setup-qwen.ps1`.

## Voice

Set `ELEVENLABS_API_KEY` in `.env` to enable:

- **Listen:** reads a verified answer aloud.
- **Mic:** transcribes your question into the input box.
- **Voice chat:** sends the question when you stop speaking, speaks the reply and listens again.

Audio and reply text are sent to ElevenLabs.

## GPU

CPU is the default. For BGE on an NVIDIA GPU under Windows, create a second environment with CUDA PyTorch and run `.\scripts\chat-gpu.ps1`. See [GPU setup](docs/operations.md#run-on-an-nvidia-gpu-on-windows).

## Accuracy

The most recent manually reviewed benchmark used the local Qwen 3.5 4B model over 165 turns on December 22, 2026:

| Run | Fully correct | Partial | Incorrect | Abstained |
| --- | ---: | ---: | ---: | ---: |
| Phase 35 | 76 (46.1%) | 8 | 12 | 69 |
| Phase 36 | 76 (46.1%) | 1 | 13 | 75 |

Phase 36 met neither its accuracy nor its latency goals. These runs predate the current default providers and the quote check on simple answers, so they do not measure today's setup. A verified answer means the automatic evidence check accepted it, not that it is certainly right. [Full records](docs/history.md).

Known limitations:

- Some correct answers are rejected by the support check.
- Some answers repeat rumors or accusations from the books as facts.
- RAPTOR and GraphRAG have not shown an accuracy gain in these benchmarks.

## Development

~~~powershell
python -m pytest -q
python -m ruff check src tests scripts
npm --prefix web run dev    # Vite on 5173, proxies /api to port 8791
npm --prefix web test       # Playwright; needs the API, Vite and Chrome
~~~

The Python suite needs no services. Some tests are skipped unless `HP_TEST_SERVER` points to a separate, empty Qdrant instance and `HP_REAL_MODELS=1` is set.

| Path | Contents |
| --- | --- |
| `src/hp_rag/` | Python package: ingestion, retrieval, pipeline, providers, web API |
| `web/` | React and TypeScript dashboard |
| `scripts/` | Setup, maintenance and benchmark scripts |
| `evaluation/` | Question sets and gold spans |
| `tests/` | Python tests on a synthetic corpus |
| `data/` | Your corpus, indexes and caches (not in Git) |

## Troubleshooting

| Symptom | What to do |
| --- | --- |
| `hp-rag` is not recognized | Activate the environment, or run `.\.venv\Scripts\hp-rag.exe`. |
| Qdrant is unreachable | Start it and check `QDRANT_URL`. |
| Index is missing or incomplete | Run `hp-rag status`, then `hp-rag inspect`. |
| `UnicodeEncodeError` when redirecting `hp-rag query` | Set `PYTHONIOENCODING=utf-8`. |
| Replies are slow | Check the stage timings. `WARM_WORKER=true` keeps models loaded between web turns but uses much more memory. |
| Quota or 401/403 errors | Check the provider key, account quota, `RPM` and `DAILY_LIMIT`. |
| Code change has no effect in the dashboard | Restart the server if `WARM_WORKER=true`; rebuild `web/` for frontend changes. |

## More documentation

- [Pipeline](docs/pipeline.md)
- [Operations](docs/operations.md): web API, auxiliary indexes, performance, storage, backups and Colab
- [Evaluation history](docs/history.md)
