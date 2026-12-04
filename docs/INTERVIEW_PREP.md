# ForgeMind – Interview Preparation

## 60-second pitch

"At Jindal Steel & Power I saw that maintenance knowledge sits in long manuals and in senior engineers' heads. I built ForgeMind, a copilot that answers maintenance questions from manuals with page-level citations, and can take a photo of a steel surface, detect the defect with my own segmentation model, and fetch the matching SOP. I treated it like a production system: hybrid retrieval with reranking, a semantic cache and model routing for cost, guardrails so it says 'I don't know' instead of guessing, and an evaluation suite that runs in CI. On my golden set, hybrid search plus reranking moved Hit@5 from __ to __, faithfulness is __, and p95 latency is __ ms."

## Likely questions and answers

**Why hybrid search instead of only embeddings?**
Embeddings handle paraphrase ("too hot" → overheating) but miss exact tokens like "NPSH" or "2x peak". BM25 is the opposite. Reciprocal Rank Fusion combines them using ranks only, so the two different score scales never need calibrating.

**Why rerank? It adds latency.**
The bi-encoder encodes query and passage separately; a cross-encoder reads them together and is much more precise. I only rerank ~30 fused candidates, which costs tens of milliseconds on CPU and lets me use the rerank score as a calibrated confidence for abstaining. Show the ablation numbers here.

**How did you choose chunk size?**
Started at ~220 words with 40 overlap, never crossing section boundaries, and added a "title | section" header to each chunk. Then compared sizes on the golden set (change `FM_CHUNK_SIZE`, rebuild, rerun eval). Mention the size that won and by how much.

**How do you stop hallucination?**
Three layers: the prompt allows only the given passages and requires a citation per sentence; low rerank confidence triggers an abstain before the LLM is called; output validation strips citation numbers that do not exist and flags answers with none. Faithfulness is measured with an LLM judge on the golden set.

**What if the semantic cache returns a wrong answer?**
Threshold is high (0.92), there is a TTL, and only grounded answers are cached. A wrong hit is worse than a miss, so the threshold is tuned on paraphrase pairs: highest hit rate with zero wrong hits. Image queries include the defect label in the key.

**How does routing save cost?**
A rule-based classifier sends short lookups to the small model (gpt-oss-20b) and reasoning, image or defect queries to the large model (gpt-oss-120b). It costs microseconds, unlike an LLM classifier. Report the small-model share and cost per 100 queries.

**Time complexity of search?**
Dense: one matrix-vector product O(N·d) plus `argpartition` O(N) for top-k. BM25: sparse CSR matrix, so a query only touches its terms' posting lists. Cache lookup is O(1) for exact matches and O(n·d) vectorised otherwise. RRF is linear in the list lengths.

**What would change at 10,000 users?**
Move vectors to Qdrant/FAISS with HNSW (sub-linear search), run the API with several workers behind a load balancer, move the cache to Redis so workers share it, move metrics to Postgres or Langfuse, serve the reranker on a GPU or use a smaller one, and add rate limiting per user.

**How do you know a change did not break quality?**
The golden set runs in GitHub Actions on every push; the build fails if Hit@5, MRR, faithfulness, citation rate or abstention accuracy fall below thresholds in `eval/thresholds.json`.

**What was the hardest bug?**
Use the real one. Example from building it: adding 200 similar maintenance log rows pushed the right manual sections out of the top 5 (Hit@5 fell to 0.81). A per-section diversity cap fixed it (back to 0.94). These two numbers were measured on the sample set with offline models; quote your own real-data numbers instead.

**What would you do next?**
Fine-tune the embedder on plant vocabulary, use thumbs-down feedback to grow the golden set, add Hindi queries, and add a parent-document step (retrieve small chunks, send the full section to the LLM).

## Numbers to know by heart

Fill these from your own runs:

- Corpus: __ PDFs, __ chunks
- Hit@5: dense __ → hybrid __ → hybrid + rerank __
- Faithfulness __ · abstention accuracy __
- p50 / p95 latency __ / __ ms · time to first token __ ms
- Cache: repeat queries __ ms vs __ ms · cost per 100 queries __
