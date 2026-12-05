# ForgeMind results on real public manuals

Run date: 2026-12-04 (Groq runs on the evening of 2026-12-04, a quota check on 2026-12-05).

**Hardware.** Windows 11 laptop, CPU only (PyTorch CPU build, 4 of 8 threads used). This CPU is slow: matrix multiplies run 2–6x slower than on a typical modern laptop, so every rerank latency below is pessimistic. The LLM runs on the Groq API free tier (`openai/gpt-oss-20b` for the small route, `openai/gpt-oss-120b` for the large route).

**Models.** Embedder `BAAI/bge-small-en-v1.5`. Reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`, with 15 candidates and max length 256.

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

The set has 56 questions, written the way an engineer would ask them rather than copied from the manuals:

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

`.env.example` now sets `FM_RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2` and `FM_MIN_RELEVANCE=0.0025`.

## 3. End to end with Groq (56 questions, `--delay 2`)

| Metric | Value |
|---|---|
| Faithfulness (LLM judge, gpt-oss-120b) | 0.941 |
| Abstention accuracy (retrieval check + model refusal) | 0.929 |
| Citation rate, as measured | 0.69 (see below) |
| p50 / p95 latency | 2.07 s / 8.75 s |
| p50 time to first token | 2.01 s |
| Cost per 100 queries | $0.025 |
| Small-model share | 64% |
| LLM failures (rewrite / judge / answer) | 0 / 0 / 0 (62 HTTP 429 retries, all recovered) |

| Cache (same 56 questions replayed) | First pass | Repeat pass |
|---|---|---|
| Average latency | 5.62 s | 1.68 s (−70%) |
| Cost | $0.0139 | $0.0061 |

**Citation bug found by this run.** gpt-oss often writes citations as `【1】` or `【1†source】` instead of `[1]`. The validator only knew `[n]`, so correctly grounded answers were counted as uncited. That is why the citation rate was 0.69.

`guardrails.normalise_citations` now converts `【n】`, `【n†…】` and grouped `[1, 2]` into `[n]` before validation, and a unit test covers it.

**A rerun after the fix is not valid.** It hit the Groq free-tier daily token limit for gpt-oss-20b (200k tokens per day). Once the limit was hit, answers fell back to "model unavailable, here are the sources". The resulting numbers (faithfulness 0.743, p95 123 s) measure the rate limit, not the system, so they are not reported as results.

To re-measure the citation rate with the fix, run the command below on a fresh daily quota:

```
python eval/run_eval.py --golden eval/golden_real.jsonl --delay 3
```

## Conclusion

1. On real manuals, hybrid retrieval with the MiniLM rerank is clearly better than naive dense RAG: Hit@5 rises from 0.826 to 0.891 and MRR from 0.722 to 0.804. Answers are well grounded (faithfulness 0.94) and cheap (about $0.025 per 100 queries).
2. The weak spot is near-domain traps: 2 of 6 (wind-turbine gearbox oil, car engine overheating) score above the threshold and get answered from loosely related manual text.
3. The threshold of 0.0025 was tuned on the same 56 questions it is reported on, and the margins are thin (o06 at 0.00063 is refused). Expect lower accuracy on new questions; a held-out set is needed.
4. Latency is dominated by CPU reranking (~1.5–1.9 s) and Groq free-tier rate limits (p95 8.7 s). A GPU or a smaller candidate pool would cut it.
5. The label for log question d04 is lenient (60 log rows match its section), and c07 (dryer dew point) was refused by the model even though the manual covers it. The post-fix citation rate is still unmeasured because of the daily quota.
