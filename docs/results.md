# Verification report

Recorded 11 December 2026 on Windows, Python 3.12.10. This report separates fixture results from the unfinished full-edition run.

## Final suite

The final `python -m pytest -q --tb=short` run passed **24 tests** in **82.41 seconds** with zero skips and two SWIG deprecation warnings. The environment had `HP_TEST_SERVER=http://127.0.0.1:16333`, `HP_REAL_MODELS=1`, `HF_HUB_OFFLINE=1`, `OMP_NUM_THREADS=3`, `GEMINI_ENABLED=false` and `RAGAS_DO_NOT_TRACK=true`. Formatting and Ruff lint passed for all 28 Python files. `python -m pip check` reported no broken requirements.

## Milestone record

| Step | Implementation and checks | Outcome and limits |
|---|---|---|
| 1 | Scaffold, typed settings, TXT, EPUB, PDF preparation and checksums. `pytest tests/test_ingest.py`, `hp validate` and EPUB fixture in `test_guards.py`. | Initial fixture passed. Seven private books, 198 numbered chapters plus epilogue, 6,292,348 cleaned characters. All 199 sections nonempty. Zero Unicode replacement characters. Sampled layout and chapter openers. Full manual proofreading pending. |
| 2 | Recursive and semantic parent-child boundaries and cache. `pytest tests/test_chunks.py`. | Two tests passed. Frozen A/D and B/C pairs, complete offsets, bounded lengths, deterministic reruns, offline gate and persistent quota. Real recursive tokenizer pass counted 6,640 children and a 400-token maximum. |
| 3 | Qdrant schema, local BGE, SQLite, publication and resume. `pytest tests/test_storage.py` with test-server and model flags. | Final suite verified all four fixture aliases and rerun safety. Restarted the Windows server and recovered 14 points. The separate real model smoke test passed in 149.02 seconds. Both model weight digests were checked against official pinned revisions. Docker was unavailable, so Compose itself remains untested. |
| 4 | Typed analysis, scope validation, native prefetch and RRF. `pytest tests/test_retrieval.py`. | Both tests passed. A toy ranking with one out-of-scope point gave 2/61 + 1/62 and 1/61 + 2/62 as expected. Qdrant 1.17.0 uses zero-based positions. No Python fusion fallback. |
| 5 | Cross-encoder, parent recovery, merge and budget, citation gate and CLI. `pytest tests/test_context.py tests/test_retrieval.py` and model smoke test. | Verified pair ordering, deduplication, source offsets, forged-ID rejection and budget exhaustion. Real Gemini token counts and answer quality pending. |
| 6 | Edition-bound questions, metrics, RAGAS adapters and benchmarks. `pytest tests/test_evaluation.py` and `test_guards.py`. | Metric and adapter tests passed. RAGAS 0.4.3 ran all three metrics with a synthetic judge. The 17 edition-specific cases split into nine dev and eight test. Independent human verification pending. |
| 7 | Seeded hierarchical summaries and typed graph extraction, eligibility, traversal and source lineage. `pytest tests/test_knowledge.py`. | Passed using synthetic evidence and mocked generation. No full-edition summaries, graph or quality claims yet. |
| 8 | LangGraph, retries, dependent hops, thread isolation and reset. `pytest tests/test_workflow.py tests/test_guards.py`. | Successful and no-retrieval paths, two-retry exhaustion, tool limits, verified dependent hop, restart and deletion passed. Also checked quota and SDK/cache routing with mocked responses. |
| 9 | `pytest tests/test_end_to_end.py`, full suite, CLI benchmark and documentation. | End-to-end synthetic A used real local embedder, Qdrant, reranker, LangGraph and mocked Gemini. Real BGE ingested all four synthetic collections. Live provider, full-edition benchmark and human evaluation still pending. |

## Synthetic performance baseline

`hp benchmark evaluation/synthetic.json --experiment A` ran seven queries against 14 synthetic passages, with real BGE-M3 and Qdrant on loopback. All seven completed with zero API calls. Each diagnostic used the same native prefetch interface and the same filter policy.

| Search | p50 ms | p95 ms |
|---|---:|---:|
| Dense | 25.59 | 27.75 |
| Learned sparse | 7.73 | 31.00 |
| Exhaustive MaxSim | 18.37 | 29.81 |
| Hybrid RRF | 31.80 | 34.35 |

Hybrid Recall@30, MRR and nDCG were each 1.0 on this small lookup task. Fixed-denominator Precision@30 was 0.0333 because each query had one relevant interval. The client averaged about 3.27 GB RSS. The entire benchmark loop per question, including model load on the first question and all four searches, had p50 0.403 seconds and p95 15.399 seconds. These numbers cannot establish full-corpus latency or answer quality. Concurrent local indexing was active.

## Private run and known issues

- The initial recursive upload exceeded the HTTP server request limit. Resuming with individual point uploads worked. The checked-in uploader also caps the aggregate number of token vectors per request at 1,000 while retaining eight-input model batches. Progress commits at the chapter boundary.
- Full-edition A was actively writing to local port 6333 at the last check. A one-time `scripts/finish-local.ps1` process waits for that writer, revalidates A, benchmarks dev, then ingests, verifies and benchmarks B. It uses six CPU threads and keeps the cloud disabled. Inspect `.runtime/index-a.err`, `.runtime/finish-local.err` and `.runtime/finish-local.log` privately. A warning about tokenizing whole chapters for offsets can appear in the first process. Actual model inputs are checked separately.
- A reboot interrupts the one-time jobs. After starting the same Qdrant store, run `.\scripts\finish-local.ps1` with no wait argument to resume, only if no previous writer is running. The job does not install a recurring task or keep the computer awake.
- Full C/D, RAPTOR, graph, chat and RAGAS judge runs require explicitly enabled Gemini. Models were checked against [the public pricing list](https://ai.google.dev/gemini-api/docs/pricing). Account availability, quotas and billing status were not tested. No Gemini request was made.
- Treat the edition questions as an initial review set. Expand it and collect human judgments before interpreting any comparison. All four experiments and extension ablations still require paired full-edition evaluation.
