# Evaluation history

Dated records, kept as written. They describe the code at the time and do not state current defaults or current accuracy.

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

The [Lockhart case](../evaluation/lockhart.json) is a development regression based on a known failure. All five answers identified the backfire and memory loss. None adequately explained his teaching role, fame and fraud. The combined configuration searched all three branches and cited evidence found by Hybrid and RAPTOR. Sirius profile 203 incorrectly attributed adoption or treated alleged murderous intent as established. Review is manual against the same references, carrying forward prior ratings for identical answers.

Mean paired latency rose from 53.4 to 75.1 seconds. BGE embedding load and compute together rose from 14.1 to 25.0 seconds and reranking load and compute from 8.1 to 13.9. Qwen load rose from 13.8 to 14.1. Timers can overlap. The two runs were separate and do not isolate the cause of the slowdown. Peak system RAM reached 99.9–100% in both runs. Peak GPU memory fell from 4,164–4,173 to 4,066 MiB. Three subsecond turns fell between hardware samples.

Run `python scripts/phase34.py --label phase36` from the GPU environment. The label selects the suite and output name. The 30 manifests and model events confirm offline Qwen 3.5 4B Q4_K_M only, with FP16 BGE and the existing FP32 collection. The 25 shared blocks matched the baseline dataset hashes, question IDs and model identity. There were no execution errors. Find the local review, ratings, hardware samples, comparison and `phase35-vs-36.csv` in `data/runs/phase36-20261222-133119`. Regenerate summaries with `python scripts/phase34_report.py data/runs/phase36-20261222-133119 --ratings data/runs/phase36-20261222-133119/ratings.csv`.

## Phase 35 comparison with Phase 34

The December 22 rerun used the same 33 questions, splits, model identity, collection and FP16 settings as Phase 34. Each arm ran once per question. The local model screen (script since removed) used six development questions with the same supporting passages. Qwen 3.5 4B passed four internal citation and verification checks, Qwen3-VL 4B passed three, and Llama 3.2 passed none. These are model self-checks. The full benchmark uses manual review against the references.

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

All seven [Sirius tests](../evaluation/sirius.json) had the same outcome across arms. Identity and declining to invent a childhood meal passed. Relationship significance and the biography were partial. Betrayal, character development and the Secret Keeper decision triggered unnecessary clarification. The correct godfather citation came from book 5 chapter 24, outside the labeled passage in book 3. Reference overlap therefore understates some valid citations. All arms had 30.4% reference recall after reranking at five. The next priority is to inspect query validation and the evidence rejected after search.

The [runner](../scripts/phase34.py) uses offline Qwen 3.5 4B Q4_K_M, CUDA FP16 BGE, FP32 Qdrant storage and the benchmark profile on an RTX 4050 Laptop GPU. It runs the 19 edition questions, eight character questions and six additional Sirius prompts, counting the shared identity question once. Automatic routing used hybrid alone 10 times, RAPTOR only alongside hybrid 3 times, GraphRAG alongside hybrid 4 times and all three 4 times. The other 12 requests bypassed retrieval.

Each turn was timed once, including in-turn model loads but excluding process startup. The interrupted last two test blocks were rerun separately. All 165 distinct turns completed. Hardware was sampled approximately once a second within turn boundaries. One short hybrid clarification had no sample. GPU peaks hit 100% and machine-wide RAM peaks hit 99.9% for all arms. Small timing differences may reflect memory pressure or execution order. Raw results and [report generator](../scripts/phase34_report.py) inputs are local under `data/runs/phase34-combined`. Alternative answer models and storage precisions were held out of this comparison.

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

For a reproducible spot check, set `$env:INDEX_SAMPLE = '2'` and run `python scripts/audit-graph.py`. The [opening-passage labels](../evaluation/opening.json) were assembled after inspecting the pilot. All six labeled name/type pairs matched. Both returned relationships matched, but two of the four labeled relationships were missing, giving 100% precision and 50% recall against that small selection. Both omissions were links between Dudley and his parents. These are diagnostic labels, not a held-out test.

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

## Dashboard checks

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
