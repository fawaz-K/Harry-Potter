# Optimized RAG pipeline

The default `PIPELINE_MODE=optimized` uses one structured planning call. Simple questions
use hybrid retrieval, BGE reranking, generation and code-based citation validation.
Complex questions assess each part separately, generate a combined answer and verify
claims against the cited passages jointly. Unsupported parts receive at most one
changed-query retrieval. Verified parts are retained and missing parts are reported.

## Configuration

| Setting | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` | `groq` | Primary model for optimized online LLM stages |
| `LLM_FALLBACKS` | `["nvidia","gemini","ollama"]` | Ordered providers used after errors, timeouts or quota failures |
| `COLBERT_ENABLED` | `false` | Include ColBERT in query encoding and search |
| `RAPTOR_ENABLED` | `false` | Search published RAPTOR indexes for summaries and themes |
| `GRAPH_ENABLED` | `false` | Search published graph indexes for multi-hop questions |
| `PIPELINE_MODE` | `optimized` | Set to `legacy` to run the previous workflow |

Set `GROQ_API_KEY`, `NVIDIA_API_KEY` and `GEMINI_API_KEY` in your environment
and enable Gemini with `GEMINI_ENABLED=true`. The final fallback uses the model
named by `OLLAMA_MODEL` on `OLLAMA_URL`. Set `OFFLINE=false` to allow cloud
providers. Offline mode skips cloud fallbacks. Rate limits immediately advance to
the next configured provider. Auxiliary indexes must be published using the existing index commands.
BGE-M3 dense/sparse retrieval and the BGE cross-encoder remain in use. Existing
collections can be reused.

The returned performance object includes stage timings, generation request counts,
provider names, retrieved passage IDs, and rejection reasons. Token-count and metadata
requests are tracked separately from generation requests.

## Paired evaluation

With Qdrant running and your configured provider available, run

```powershell
.\.venv\Scripts\python.exe scripts/compare_pipelines.py evaluation/edition.json --split dev
```

Use `--ids 1 2` for a smaller run and `--split test` for the held-out split. The
script alternates execution order, disables vector and response caches, and uses
the configured primary and corpus. Use `--no-fallbacks` to isolate the primary
for comparison, or `--offline --provider qwen` for local-only evaluation. It writes
`evaluation/pipeline-comparison.json` by default. Use `--output` to change the path.
Accuracy is reported as reference token F1 and gold-span citation accuracy and
completeness. Add `--judge` for a model-based semantic correctness grade. Judge calls and
time are excluded from pipeline measurements. Token F1 can miss paraphrases and
model judgments benefit from manual review. The summary includes mean and p50/p95
latency, and mean generation calls per question.
