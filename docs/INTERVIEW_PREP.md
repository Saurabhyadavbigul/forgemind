# ForgeMind – Interview Preparation

Every number here is measured and backed by [docs/RESULTS.md](RESULTS.md) and [eval/results/real_run_2026-12-04.json](../eval/results/real_run_2026-12-04.json). If you change the system, re-measure before you quote a number.

## 60-second pitch

"At Jindal Steel & Power I saw that maintenance knowledge sits in long manuals and in senior engineers' heads. I built ForgeMind, a copilot that answers maintenance questions from public equipment manuals with page-level citations, and says 'not in the manuals' instead of guessing. I treated it like a production system:
- hybrid retrieval with a cross-encoder rerank;
- a calibrated abstain threshold;
- an answer cache and model routing for cost;
- an evaluation suite.

On 1527 chunks of DOE and OSHA manuals, reranking moved Hit@5 from 0.826 for plain vector search to 0.891, and MRR from 0.722 to 0.804. An LLM judge rates the answers 0.94 faithful, and p95 latency is 8.7 seconds on a laptop CPU with the Groq free tier. The defect workflow maps a surface-defect type to its SOP; it is built to take an ONNX image model, but the demo uses a manual defect pick because I haven't packaged a trained model yet."

## Likely questions and answers

**Why hybrid search instead of only embeddings?**
Embeddings handle paraphrase ("too hot" → overheating) but miss exact tokens like "NPSH" or "2x peak"; BM25 is the opposite. Reciprocal Rank Fusion combines them using ranks only, so the two score scales never need calibrating. On the real set, hybrid alone gives Hit@5 0.848 vs 0.826 dense, and BM25 alone gives 0.717.

**Why rerank? It adds latency.**
It is the biggest quality gain (+6.5 points Hit@5, +0.08 MRR) and also the slowest stage: about 1.4–1.9 s per question on my laptop CPU for 15 candidates at 256 tokens. I compared it with `bge-reranker-base`, which was ~6x slower and slightly worse on the real set, and I cut the candidates from 30 to 15. The rerank score is *not* a calibrated probability; I use it as a ranking signal and tune an abstain threshold per reranker on the golden set.

**How did you choose the abstain threshold, and does it generalise?**
I scored all 56 golden questions, including 6 near-domain traps, and picked the threshold with the best abstention accuracy: 0.0025 for MiniLM, 0.946 in-sample. The honest number is leave-one-out accuracy, 0.893, because the threshold was tuned on the same questions and there are only 10 negatives. Two traps still pass the threshold and rely on the model refusing. Next step: a held-out set with 30+ negatives.

**Who wrote the golden set? Isn't it biased?**
An LLM assistant wrote it after reading the chunks, and I verified every label and evidence sentence with a script. It is biased: 43% of question words appear in the gold chunk vs 7% for a random chunk. That is why the next step is a held-out set written by people who have not seen the chunks.

**How did you choose chunk size?**
220 words with 40 overlap, never crossing section boundaries, plus a "title | section" header on each chunk. I have **not** run a chunk-size sweep yet. One known issue: about 30% of (question, chunk) pairs exceed the reranker's 256-token window, so the reranker does not see the end of long chunks. Smaller chunks are the first thing I would test.

**How do you stop hallucination?**
Three layers, and I know their limits:
- The prompt allows only the numbered passages and requires a citation per sentence.
- Low rerank confidence stops the request before the LLM is called.
- Output validation strips citation numbers that do not exist and flags answers with none.

Faithfulness is measured with an LLM judge (0.941). I have not validated the judge against human labels yet, so I present it as an estimate.

**What if the cache returns a wrong answer?**
I found exactly this in my own audit. With bge-small, "Can I open the terminal box while it is energized?" and "…after it is de-energized?" have cosine 0.943, above my 0.92 threshold, so the opposite answer was served. The cache is now exact-match by default (normalised text + mode + defect). Similarity matching is opt-in, and a hit must also have the same numbers, the same negation/contrast words and ≥ 0.8 word overlap. 17 contrast pairs are tested to never hit.

**How do you handle prompt injection?**
A regex filter catches common phrasings: English, Hinglish, Hindi, look-alike letters, base64. It is only a first-line filter. The real defences are structural: answers come only from numbered passages, citations are validated, and low-confidence questions are refused. My first version blocked real questions like "which relay should act as the backup", so I keep a 30-question regression suite (15 attacks, 15 real questions).

**How does routing save cost?**
A rule-based classifier sends short lookups to gpt-oss-20b and reasoning or defect questions to gpt-oss-120b. In the real run, 64% of questions went to the small model. Cost per 100 queries is an *estimate* (~$0.025) from list prices I set in the code; on the free tier I actually paid nothing.

**Time complexity of search?**
- Dense search: one matrix-vector product, O(N·d), plus `argpartition`, O(N), for top-k.
- BM25: a sparse CSR matrix, so a query only touches its terms' posting lists.
- Cache: an exact lookup is O(1).

At 1527 chunks the dense index is 2.2 MB and BM25 0.8 MB; even at 100x that is a few hundred MB. The real scaling limit is index build time (6 minutes on my CPU today).

**What would change at 10,000 users?**
- Move vectors to Qdrant/FAISS with HNSW.
- Run several API workers with a shared Redis cache.
- Move metrics to Postgres or Langfuse.
- Serve the reranker on a GPU.
- Add per-user rate limits.

The public demo already has a daily LLM budget, a per-session question cap, and hashed query logs.

**How do you know a change did not break quality?**
CI runs the golden set on every push with offline stand-in models, which catches pipeline regressions. Real-model quality is measured separately with the real-manual golden set (`--golden eval/golden_real.jsonl`). That run is checkpointed so free-tier rate limits cannot corrupt the numbers.

**What was the hardest bug?**
Pick one of these real ones:
- **Citations.** gpt-oss writes citations as `【1】`, so grounded answers were counted as uncited (citation rate 0.69). I fixed it by normalising the format.
- **Rate limits.** The free-tier daily token limit silently turned answers into fallbacks and made a run look clean. The eval now counts pipeline fallbacks and checkpoints only clean answers.
- **Cache.** The opposite-question cache hit described above.

**What would you do next?**
- A held-out, human-written golden set and a check of the judge against human labels.
- Smaller chunks for the 256-token reranker window.
- Hindi/Hinglish queries: they currently always abstain, because the embedder and BM25 are English-only.
- A trained ONNX defect model with a reported accuracy.

## Numbers to know by heart

- Corpus: 4 public PDFs (3 DOE sourcebooks + OSHA 3120), plus a demo SOP and synthetic logs; 1527 chunks.
- Hit@5: dense 0.826 → hybrid 0.848 → hybrid + rerank 0.891. MRR: 0.722 → 0.697 → 0.804.
- Faithfulness 0.941 (LLM judge, unvalidated). Abstention accuracy 0.929 end to end; threshold leave-one-out 0.893.
- Latency: p50 2.07 s, p95 8.7 s, time to first token 2.0 s. Rerank 1.4–1.9 s of that, on CPU.
- Cache: an exact hit takes ~70 ms. Replaying the 56 questions cut average latency 70% (5.6 s → 1.7 s).
- Cost: ~$0.025 per 100 queries, estimated from list prices; $0 actually spent on the free tier.
