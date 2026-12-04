# Reranker comparison: quality vs speed

Run on 2026-12-04 with `python eval/run_eval.py --retrieval-only` on `eval/golden_set.jsonl`
(32 answerable + 4 out-of-scope questions, sample docs, 242 chunks). Embedder: `BAAI/bge-small-en-v1.5`.
Hardware: Windows laptop CPU (torch 2.15 CPU, 4 threads). Quality columns are for `hybrid_rerank` mode.
Rerank p50 = cross-encoder time only, per question. `FM_LLM_PROVIDER=offline` was set so no LLM was called.

| Config | hit@5 | MRR | recall@5 | rerank p50 ms | suggested min_relevance |
|---|---|---|---|---|---|
| 1. bge-reranker-base, 15 candidates | 0.938 | 0.917 | 0.938 | 5386 | 0.0005 |
| 2. bge-reranker-base, 8 candidates | 0.938 | 0.917 | 0.938 | 2858 | 0.0005 |
| **3. ms-marco-MiniLM-L-6-v2, 15 candidates** | **0.938** | **0.938** | **0.938** | **595** | **0.0001** |
| 4. ms-marco-MiniLM-L-6-v2, 30 candidates | 1.000 | 0.954 | 0.984 | 1386 | 0.0002 |
| *Reference: dense only, no rerank* | *1.000* | *0.964* | *0.984* | *0* | *n/a (no confidence)* |

## Abstain threshold

Highest top-1 rerank score seen on the 4 out-of-scope questions, against the lowest seen on the 32 answerable ones:

| Model | out-of-scope max | in-scope min | in-scope below the old 0.15 |
|---|---|---|---|
| bge-reranker-base | 3.7e-5 | 0.0069 | 3 / 32 (wrongly abstained) |
| MiniLM-L-6, 15 candidates | 1.3e-5 | 0.0012 | 2 / 32 |
| MiniLM-L-6, 30 candidates | 1.3e-5 | 0.0028 | 2 / 32 |

Each suggested threshold sits roughly at the geometric middle of the gap, so all 36 questions are separated correctly.
These thresholds come from only 4 clearly off-topic questions. Re-check them on a real-data golden set
that includes near-topic out-of-scope questions.

## Conclusion

1. MiniLM-L-6 with 15 candidates is about 9x faster than bge-reranker-base (595 ms vs 5386 ms) and has a slightly higher MRR (0.938 vs 0.917), so it is the new default.
2. Cutting bge to 8 candidates halves its latency without changing quality, but it is still about 5x slower than MiniLM. MiniLM with 30 candidates gives the best MRR (0.954), but at 1.4 s it exceeds the 1 s budget.
3. The old `FM_MIN_RELEVANCE=0.15` wrongly abstained on 2-3 answerable questions with either model. Both rerankers push off-topic questions below 1e-4, so the threshold must be tuned per model (0.0001 for MiniLM). On this small sample set, dense-only retrieval still ranks best (MRR 0.964), so confirm these choices on real manuals.
