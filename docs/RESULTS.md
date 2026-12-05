# ForgeMind results on real public manuals

Run date: 2026-12-04 (Groq runs on the evening of 2026-12-04, a quota check on 2026-12-05).

**Hardware.** Windows 11 laptop, CPU only (PyTorch CPU build, 4 of 8 threads used). This CPU is slow: matrix multiplies run 2–6x slower than on a typical modern laptop, so every rerank latency below is pessimistic. The LLM runs on the Groq API free tier (`openai/gpt-oss-20b` for the small route, `openai/gpt-oss-120b` for the large route).

**Models.** Embedder `BAAI/bge-small-en-v1.5`. Reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`, with 15 candidates and max length 256. These are now the defaults in `forgemind/config.py` and in the Docker image, so a fresh deploy runs this setup.

**Evidence.** The metrics behind every number on this page (no answer text) are in [`eval/results/real_run_2026-12-04.json`](../eval/results/real_run_2026-12-04.json).

## Corpus

| File | Source | Pages | Chunks |
|---|---|---|---|
| doe_compressed_air.pdf | US DOE, compressed air sourcebook | 114 | 467 |
| doe_motors.pdf | US DOE, motor systems sourcebook | 96 | 310 |
| doe_pumps.pdf | US DOE, pumping systems sourcebook | 122 | 442 |
| osha_3120_lockout.pdf | OSHA 3120, control of hazardous energy | 45 | 99 |
| maintenance_logs.csv | sample plant logs | – | 200 |
| surface_defects_sop.md | sample defect SOP | – | 9 |
| **Total** | 6 files | 377 | **1527** |

## Golden set: `eval/golden_real.jsonl`

The set has 56 questions, phrased the way an engineer would ask them rather than copied from the manuals.

**Who wrote it.** The questions were written by an LLM assistant (Claude) while building this project, after it had read the indexed chunks. On average, 45% of a question's content words (median 43%) appear in its evidence chunk, against 7% for a random chunk (`python scripts/question_overlap.py eval/golden_real.jsonl`). Retrieval scores on this set are therefore likely optimistic. Section 4 tests a held-out set written without access to the chunks.

The set contains:

- **46 answerable:** 12 on motors, 12 on pumps, 12 on compressed air, 6 on OSHA lockout/tagout, and 4 on the defect SOP and maintenance logs.
  - Each label (document and section) and its evidence sentence was checked against `data/index/chunks.jsonl` by `scripts/check_golden.py`, which found 0 problems.
  - `eval/golden_real_review.md` holds 10 random questions with their chunk text for a manual check.
- **10 unanswerable:**
  - 4 off-topic questions: cricket, a recipe, a movie, a translation.
  - 6 near-domain traps, such as a car engine overheating, home AC gas, a laptop fan, an excavator swing motor, boiler feedwater chemistry and wind-turbine gearbox oil. These sound like maintenance questions, but the manuals do not answer them.

## 1. Retrieval ablation (46 answerable questions, k = 5, LLM offline)

| Mode | Hit@5 | MRR | Recall@5 | p50 retrieval |
|---|---|---|---|---|
| Dense only (naive RAG) | 0.826 | 0.722 | 0.826 | ~40 ms |
| Sparse only (BM25) | 0.717 | 0.589 | 0.717 | 0.3 ms |
| Hybrid (RRF) | 0.848 | 0.697 | 0.848 | ~40 ms |
| **Hybrid + MiniLM rerank** | **0.891** | **0.804** | **0.880** | 1.4–1.9 s |
| Hybrid + bge-reranker-base | 0.870 | 0.778 | 0.870 | ~11.5 s |

Rerank adds +6.5 points of Hit@5 and +0.08 MRR over dense-only. On this real data MiniLM beats bge-reranker-base and is about 6x faster, so it stays the default. Turning on query rewrite did not change Hit@5 (0.891).

## 2. Abstain threshold (`FM_MIN_RELEVANCE`)

The pipeline refuses to answer when the top rerank score of the first retrieval pass is below the threshold. The table shows top scores for MiniLM.

| Group | Top score |
|---|---|
| Off-topic, highest | 0.000019 |
| Trap t06 (wind turbine gearbox oil) | 0.083 |
| Trap t01 (car engine overheating) | 0.032 |
| Trap t04 (excavator swing motor) | 0.0022 |
| Traps t02, t05, t03 | 0.00077, 0.00008, 0.000075 |
| Lowest answerable: o06, o02, c08 | 0.00063, 0.0029, 0.0098 |

| Reranker | Best threshold | Abstention accuracy | Answerable wrongly refused | Unanswerable wrongly answered |
|---|---|---|---|---|
| **MiniLM (chosen)** | **0.0025** | 0.946 | 1/46 (o06) | 2/10 (traps t06, t01) |
| bge-reranker-base | 0.0251 | 0.946 | 3/46 | 0/10 (margin 0.0245 vs 0.0258) |

**These accuracies are optimistic.** The threshold was tuned and reported on the same 56 questions, and only 10 of them are negatives.

| Reranker | In-sample accuracy | Leave-one-out accuracy | Bootstrap threshold, 5–95% range |
|---|---|---|---|
| MiniLM | 0.946 | **0.893** | 0.00011–0.0076 |
| bge-reranker-base | 0.946 | **0.929** | 0.0002–0.0274 |

Leave-one-out means: for each question, choose the threshold on the other 55, then test on that question. It is the more honest estimate. The wide bootstrap range shows that the threshold is not stable with this few negatives.

The MiniLM row is reproduced by `python scripts/calibrate_threshold.py` (1000 bootstrap resamples, seed 0). It picks 0.0026, the geometric middle of the same score gap as the configured 0.0025, so both make identical decisions on these 56 questions.

The calibrated thresholds are now the per-reranker defaults in `forgemind/config.py`: MiniLM 0.0025, bge-reranker-base 0.0251, and 0.15 for the offline lexical fallback. `FM_MIN_RELEVANCE` overrides them.

## 3. End to end with Groq (56 questions, `--delay 2`)

| Metric | Value |
|---|---|
| Faithfulness (LLM judge, gpt-oss-120b; not checked against human labels) | 0.941 |
| Abstention accuracy (retrieval check + model refusal) | 0.929 |
| Citation rate, as measured | 0.69 (see below) |
| p50 / p95 latency | 2.07 s / 8.75 s |
| p50 time to first token | 2.01 s |
| Cost per 100 queries | ~$0.025, estimated from the placeholder list prices in `forgemind/llm/pricing.py` (actual spend on the free tier: $0) |
| Small-model share | 64% |
| LLM failures (rewrite / judge / answer) | 0 / 0 / 0 (62 HTTP 429 retries, all recovered) |

| Cache (same 56 questions replayed) | First pass | Repeat pass |
|---|---|---|
| Average latency | 5.62 s | 1.68 s (−70%) |
| Cost (estimated) | $0.0139 | $0.0061 |

The replay sends exactly the same questions again, so these are exact-match hits. That is still what the cache does today: similarity matching is now opt-in (`FM_SEMANTIC_CACHE`) after the audit showed it can serve the answer to the opposite question. An exact hit takes ~70 ms on this laptop, mostly the query embedding. The repeat pass averages 1.68 s because unanswerable and ungrounded answers are never cached, so those questions run again.

**Citation bug found by this run.** gpt-oss often writes citations as `【1】` or `【1†source】` instead of `[1]`. The validator only knew `[n]`, so correctly grounded answers were counted as uncited. That is why the citation rate was 0.69.

`guardrails.normalise_citations` now converts `【n】`, `【n†…】` and grouped `[1, 2]` into `[n]` before validation, and a unit test covers it.

**A rerun after the fix is not valid.** It hit the Groq free-tier daily token limit for gpt-oss-20b (200k tokens per day). Once the limit was hit, answers fell back to "model unavailable, here are the sources". The resulting numbers (faithfulness 0.743, p95 123 s) measure the rate limit, not the system, so they are not reported as results.

To re-measure the citation rate with the fix, run the command below on a fresh daily quota. It checkpoints every question, and only clean answers count:

```
python eval/run_eval.py --golden eval/golden_real.jsonl --delay 3 --skip-cache-eval --stop-on-quota --judge-model qwen/qwen3.8-27b
```

Note that `--judge-model` changes the judge, so the new faithfulness number is not directly comparable to 0.941.

**Checking the judge.** `python scripts/judge_review.py` samples 20 judged answers from the newest checkpoint (fixed seed) into `eval/judge_review.md`. Each entry shows the question, the answer, the passages the judge saw and its verdict. Mark each one agree or disagree, then run `python scripts/judge_review.py --score` for the judge-human agreement rate. Until that is done, faithfulness numbers remain unvalidated.

## 4. Held-out set: Hinglish plant-floor questions

`eval/golden_heldout.jsonl` has 25 questions **written without access to the indexed text, in Hinglish plant-floor language** (for example *"pump ki bypass line saal bhar se khuli padi hai, isme kuch nuksaan hai kya?"*). 20 are answerable and 5 are traps (bike engine, home fridge, car AC, laptop fan, DG-set battery). The question wording is unchanged from `eval/my_questions.txt`. Labels were found by searching the chunks and are listed with 300 characters of each gold chunk in `eval/heldout_labels_review.md` for a human check. 4 questions (h01, h08, h12, h14) are only partly covered by the manuals and are flagged there. The threshold was **not** tuned on this set.

**Word overlap with the gold chunk** (`scripts/question_overlap.py`; English stopwords and Hinglish function words removed):

| Set | Answerable | Gold chunk, mean | Gold chunk, median | Random chunk |
|---|---|---|---|---|
| golden_real (LLM-written, had read the chunks) | 46 | 45% | 43% | 7% |
| golden_heldout (Hinglish, no access to the chunks) | 20 | 21% | 20% | 5% |

**Retrieval** (answerable questions, k = 5, LLM offline, `scripts/calibrate_threshold.py`):

| Mode | golden_real Hit@5 | golden_real MRR | heldout Hit@5 | heldout MRR |
|---|---|---|---|---|
| Dense | 0.826 | 0.722 | 0.35 | 0.204 |
| Hybrid | 0.848 | 0.697 | 0.35 | 0.235 |
| Hybrid + MiniLM rerank | 0.891 | 0.804 | **0.45** | **0.333** |

**Abstention with the threshold fixed from golden_real (0.0026; the configured 0.0025 gives the same result):** accuracy **0.24**. All 5 traps are refused, but 19 of 20 answerable questions are refused too. Only h13 is answered.

Why: the MiniLM cross-encoder (ms-marco) and bge-small are English models. On Hinglish, the top rerank score falls to 0.00002–0.003, 10 to 1000 times lower than on English questions, and it overlaps the trap scores (traps 0.00001–0.00003, answerable 0.00002–0.0029). At the time of this measurement, the live pipeline did not fix this (section 5 does). It rewrote a query only when it had 12 words or fewer, and all 20 answerable held-out questions are longer (13–22 words). So an end-to-end run would have refused most of them as well.

Evidence: [`eval/results/heldout_calibration_2026-12-05.json`](../eval/results/heldout_calibration_2026-12-05.json). The end-to-end run on this set is still to do. Each golden set has its own checkpoint (`eval/reports/e2e_checkpoint_<set>.jsonl`), so this run does not overwrite a golden_real run:

```
python eval/run_eval.py --golden eval/golden_heldout.jsonl --delay 3 --skip-cache-eval --stop-on-quota --judge-model qwen/qwen3.8-27b
```

## 5. Hinglish fix

**What changed in the pipeline:**
- **Language detection (no LLM).** `forgemind/agent/language.py` flags a question as Hinglish or Hindi in two cases: it contains Devanagari, or it has at least 2 romanized Hindi function words (hai, nahi, kya, raha, ke, se, ...) that make up at least 15% of the words, with at least one of them unambiguous. Words that are also English ("me", "to", "do", "hum") count only next to a clearly Hindi word. On all 56 golden_real and 36 sample-set questions it detects **0 false positives**. It flags 25 of 25 held-out questions. The word list and both thresholds were fixed before the detector was run on the held-out set.
- **Translation.** A detected question is translated once by the small model with the prompt *"Translate this plant maintenance question into precise technical English for searching equipment manuals. Keep numbers, units and equipment names. Output only the question."* The pipeline then:
  - caches the translation by exact text;
  - retrieves with `[English, original]`, so the English text drives the rerank and the abstain confidence;
  - logs the language and the translation in the request stages (hashed on a public demo);
  - searches with the original question if the translation fails.
- **Rewrite.** Adaptive rewrite now runs whenever the rerank confidence is below `FM_REWRITE_BELOW`, whatever the question's length. It never runs after a translation.
- **Answer language.** The answer prompt now asks for a reply in the user's language style (Roman-script Hinglish for a Hinglish question), with technical terms and `[n]` citations kept. The refusal sentence stays in English, because the pipeline detects refusals by that exact sentence.

**Measurement.** `python scripts/calibrate_threshold.py --json ...` was run with the LLM offline. Only the 25 held-out translations were live Groq calls (`openai/gpt-oss-20b`). They are stored in `eval/reports/translations_cache.json`, so reruns make no calls. No threshold or parameter was tuned on the held-out set. The abstain threshold is still the one chosen on golden_real (0.0026; the configured 0.0025 gives identical results).

| Set / mode | Hit@5 before | Hit@5 after | MRR before | MRR after |
|---|---|---|---|---|
| heldout, dense | 0.35 | **0.70** | 0.204 | **0.472** |
| heldout, hybrid | 0.35 | **0.60** | 0.235 | **0.400** |
| heldout, hybrid + rerank | 0.45 | **0.75** | 0.333 | **0.512** |
| golden_real, dense | 0.826 | 0.826 | 0.722 | 0.722 |
| golden_real, hybrid | 0.848 | 0.848 | 0.697 | 0.697 |
| golden_real, hybrid + rerank | 0.891 | 0.891 | 0.804 | 0.804 |

| Held-out abstention, fixed threshold | Before | After |
|---|---|---|
| Accuracy | 0.24 | **0.80** |
| Answerable wrongly refused | 19 / 20 | 3 / 20 (h07, h14, h19) |
| Traps wrongly answered | 0 / 5 | 2 / 5 (h23 car AC gas, h24 laptop fan) |

golden_real does not regress: its questions are English, are never translated, and every number is identical.

**Honest notes:**
- **The held-out set has now been looked at.** Before this fix its questions, labels, retrieval failures and translations were all inspected. No parameter was fitted to it, but it is no longer a clean test set. Final claims need a fresh, untouched set written the same way.
- **Translation errors remain.** h16 *"pressure kam aa raha"* (pressure is low) became *"If the pressure is high"*. h03 *"chhoti lagwayein"* (fit a smaller motor) became *"throttled or otherwise limited"*. Retrieval for h03 still found the right section.
- **Traps.** Two traps now pass the threshold after translation: car AC gas at 0.0040 and laptop fan at 0.0029. Like the English traps t01 and t06, they rely on the model refusing.
- **Cost.** A Hinglish question costs one extra small-model call; a repeated text costs nothing. Without the 12-word limit, more low-confidence English questions now get a rewrite call too. The numbers above measure only the first retrieval pass, so the end-to-end runs must be repeated to see the full effect.

Evidence, including all 25 translations: [`eval/results/hinglish_fix_2026-12-05.json`](../eval/results/hinglish_fix_2026-12-05.json).

## 6. Vector backends: NumPy vs Qdrant (v2, step 2)

The dense search is now pluggable (`FM_VECTOR_BACKEND=numpy|qdrant`). NumPy stays the default. BM25, RRF, the rerank and the abstain rule are the same for both backends. Qdrant holds the same normalised vectors as `dense.npy`, with the DOT distance, so exact Qdrant search returns the NumPy scores. Each point carries `doc`, `section`, `page`, `source_type` and `equipment_type`, so the v2 tools can filter by them; NumPy applies the same filters with a mask.

**Correctness first.** golden_real retrieval was rerun in-process for every mode with the bge embedder, the MiniLM rerank and the offline LLM. It gives **identical** Hit@5, MRR and Recall@5 with NumPy, with Qdrant in-memory and with the Qdrant server in exact mode. The values are the same as section 1: hybrid + rerank 0.891 / 0.804. The offline CI gate also gives identical numbers on v1.0, on v2 with NumPy and on v2 with Qdrant.

**Benchmark** (`python scripts/bench_vector_backends.py`):
- Setup: CPU-only laptop (Ryzen 5 3550H, 13.9 GB RAM, about 2.4 GB free during the runs), k = 10, single queries after 10 warm-up queries.
- Real queries: the 56 golden_real questions. Synthetic queries: 200 noisy copies of random rows.
- Recall@10 is measured against exact NumPy top-10.
- The Qdrant server is 1.20.3 in Docker Desktop on the same laptop, with default HNSW settings (m 16, ef_construct 100) and no tuning.

| Data | Backend | Build | Process RAM Δ | p50 | p95 | Recall@10 |
|---|---|---|---|---|---|---|
| Real, 1,527 × 384 | **NumPy** | 0.0 s | 2 MB | **0.14 ms** | 0.20 ms | 1.0 |
| | Qdrant in-memory | 1.7 s | 61 MB | 2.8 ms | 3.6 ms | 1.0 |
| | Qdrant local, NVMe SSD | 9.8 s (reopen 0.14 s) | 67 MB | 1.0 ms | 1.6 ms | 1.0 |
| | Qdrant local, SATA HDD | **354.9 s** (reopen 0.16 s) | 65 MB | 0.9 ms | 1.1 ms | 1.0 |
| | Qdrant server, exact | 12.7 s | 59 MB client | 15.9 ms | 18.8 ms | 1.0 |
| | Qdrant server, HNSW | 8.9 s | 60 MB client | 16.1 ms | 21.5 ms | 1.0 * |
| Synthetic, 100,000 × 384 | **NumPy** | 0.03 s | 147 MB | **6.3 ms** | 6.6 ms | 1.0 |
| | Qdrant in-memory | 15.9 s | 375 MB | 97.1 ms | 117.0 ms | 1.0 |
| | Qdrant local, NVMe SSD | 650.8 s (reopen 33.0 s) | 377 MB | 16.7 ms | 19.0 ms | 1.0 |
| | Qdrant server, exact | 144.0 s | 64 MB client | 18.8 ms | 35.9 ms | 1.0 |
| | Qdrant server, HNSW | 136.7 s | 62 MB client | 11.3 ms | 31.4 ms | **0.45** |
| Synthetic, 1,000,000 × 384 | all | not run | | | | |

\* At 1,527 points the collection is below Qdrant's indexing threshold. That HNSW row is therefore a full scan, not a graph search.

**What the numbers say:**
- **NumPy is the fastest backend at every size measured here**: 0.14 ms on the real index, 6.3 ms at 100k. No Qdrant mode beat it on latency, so v2 claims no speed gain from Qdrant. It keeps NumPy as the default.
- **The Qdrant server costs about 15 ms per query** on this laptop even for 1,527 points. That is mostly the HTTP round trip into Docker. Against an end-to-end time dominated by the 1.4–1.9 s rerank, it is small but real.
- **HNSW on the synthetic set:** p50 is 11.3 ms against 18.8 ms for exact search on the server, but recall@10 is only **0.45** with default settings. Random 384-dim vectors are a worst case for HNSW: only the first neighbour is clearly separated and the other nine are nearly tied. This says nothing about real embeddings, and `hnsw_ef` was not tuned.
- **Qdrant local mode is slow to build.** qdrant-client writes every point with its own SQLite commit, so build time depends on disk sync latency. The real index took 9.8 s on the NVMe SSD and 354.9 s on the HDD. 100k points took 650.8 s on the SSD and were not run on the HDD; at that rate it would take hours. A built folder reopens in about 0.15 s (1.5k points) and 33 s (100k).
- **Local mode allows one process.** The API and the UI cannot both open the folder. The second process gets an error that says to run the server: `docker compose --profile qdrant up -d qdrant`, then `FM_QDRANT_URL=http://localhost:6333`.
- **Why add Qdrant at all:**
  - metadata filtering at scale (payload indexes on the server);
  - several processes sharing one index;
  - a path past what fits in RAM.
  These benefits are design reasons; this benchmark did not measure them.

**Not measured or not reliable:**
- **1M vectors were skipped.** By the script's estimate they needed 4.8 GB (NumPy) to 9.1 GB (Qdrant), with about 2.2–2.9 GB free.
- **Qdrant server memory.** The `docker stats` delta (5–99 MB) did not grow with the data: 100k vectors are 146 MB raw. The server keeps vectors in memory-mapped storage that this method does not count, so the column is left out.
- **Qdrant in-memory vs local query times.** In-memory was 97 ms at 100k, measured right after inserting; local was 16.7 ms, measured after reopening the folder. Both use the same client search code. The gap was not investigated.

Evidence: [`eval/results/vector_backends_2026-12-05.json`](../eval/results/vector_backends_2026-12-05.json): two runs, the second adding the server rows and the server parity.

## Conclusion

1. On real manuals, hybrid retrieval with the MiniLM rerank is clearly better than naive dense RAG: Hit@5 rises from 0.826 to 0.891 and MRR from 0.722 to 0.804. The LLM judge rates the answers as well grounded (0.94, unvalidated), and the estimated cost is about $0.025 per 100 queries.
2. The weak spot is near-domain traps: 2 of 6 (wind-turbine gearbox oil, car engine overheating) score above the threshold. They then depend on the model refusing; in one audit spot check, gpt-oss-120b did refuse the car-engine question.
3. The threshold of 0.0025 was tuned on the same 56 questions it is reported on, and the margins are thin (o06 at 0.00063 is refused). Leave-one-out accuracy is 0.893, not 0.946. The set was written by an LLM that had read the chunks.
4. Latency is dominated by CPU reranking (~1.5–1.9 s) and Groq free-tier rate limits (p95 8.7 s). A GPU or a smaller candidate pool would cut it.
5. The label for log question d04 is lenient (60 log rows match its section), and c07 (dryer dew point) was refused by the model even though the manual covers it. The post-fix citation rate is still unmeasured because of the daily quota.
6. **Hinglish:** on the held-out set, the English-only models gave Hit@5 0.45 and refused 19 of 20 answerable questions (section 4). Translating the query first (section 5) raises Hit@5 to 0.75 and abstention accuracy from 0.24 to 0.80, and golden_real does not change. Remaining issues: translation mistakes, and 2 traps now pass the threshold. The held-out set has been inspected, so the next claim needs a fresh test set.
7. **Vector backends:** Qdrant (in-memory, local or server, exact) returns exactly the NumPy results on golden_real. At 1.5k and 100k vectors NumPy is still the fastest, so it stays the default. Qdrant is there for filters, sharing between processes and larger corpora, not for speed at this size.
