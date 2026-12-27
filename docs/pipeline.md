# Optimized RAG pipeline

The pipeline uses one structured planning call. Simple questions
use hybrid retrieval, BGE reranking, generation, code-based citation validation and one
model check, with exact quotes, that the cited passages support the answer. A rejected
simple answer is searched once more using words the narration would likely use.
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
| `CLOUD_CONTEXT` | `6144` | Cloud prompt budget when a local fallback limits `CONTEXT_WINDOW` |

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
