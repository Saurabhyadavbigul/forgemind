# ForgeMind – AI Maintenance Copilot for Steel Plants

ForgeMind answers steel-plant maintenance questions from equipment manuals and SOPs, with page-level citations, and says "not in the manuals" instead of guessing. An engineer types a problem ("conveyor motor is overheating") or picks a surface-defect type to get the matching SOP. A photo can replace the manual pick once an ONNX defect model is installed; this repository does not ship a trained model. Every request is measured for quality, latency and cost.

**Live demo:** _add link_ · **Demo video:** _add link_

## Architecture

```
query / defect type / image
   │
   ├─ Input guardrails ── too short, too long or injection pattern → blocked (first-line filter only)
   ├─ Defect tool (optional ONNX model; manual defect pick when no model is loaded) → SOP query
   ├─ Answer cache ── exact match on normalised text + mode + defect → answer in ~70 ms, $0
   ├─ Router ── small model (simple) | large model (reasoning / defect)
   ├─ Hinglish / Hindi detection → one cached translation to English for search
   ├─ Hybrid retrieval: BM25 + bge dense vectors (NumPy default | Qdrant) → RRF fusion
   ├─ Query rewrite (only when the first retrieval is not confident)
   ├─ Cross-encoder rerank of the top 15 → diversity cap → top 5
   ├─ Abstain if rerank confidence < calibrated threshold ("not in the manuals")
   ├─ LLM answer, streamed, with [n] citations → citation validation
   └─ Metrics: stage latency, tokens, estimated cost, feedback → SQLite → dashboard
```

## Key engineering decisions

| Decision | Why |
|---|---|
| Hybrid BM25 + dense with Reciprocal Rank Fusion | Manuals mix exact codes ("NPSH", "2x peak") that BM25 finds and paraphrases ("too hot") that embeddings find. RRF fuses by rank, so no score calibration is needed. |
| Cross-encoder rerank on the top 15 fused candidates only | It is the most precise stage and the slowest: **~1.4–1.9 s per question on a laptop CPU**, most of the end-to-end time. `bge-reranker-base` was ~6x slower and no better on the real set ([comparison](docs/RERANKER_COMPARISON.md)). |
| Structure-aware chunking with contextual headers | Chunks never cross section boundaries; each chunk is prefixed with "title \| section" so short steps stay retrievable. |
| Diversity cap (max 2 chunks per section) | Stops near-duplicate chunks (e.g. 50 similar log rows) from filling the context. Offline sample set: Hit@5 0.81 → 0.91. Real golden set: no change (0.891 either way). |
| BM25 as a sparse CSR matrix, dense search with `argpartition` | Query cost O(posting lists) and O(N) top-k instead of a full sort. |
| Pluggable vector store: NumPy default, Qdrant optional (`FM_VECTOR_BACKEND`) | Measured, not assumed: NumPy took 0.14 ms per query on the real index and 6.3 ms at 100k vectors. Qdrant took ~1–3 ms embedded and ~16–19 ms as a Docker server, with identical golden_real results. Qdrant is there for metadata filters, one index shared by the API and UI, and larger corpora ([benchmark](docs/RESULTS.md#6-vector-backends-numpy-vs-qdrant-v2-step-2)). |
| Exact-match answer cache; similarity matching opt-in | Embeddings put opposite questions almost on top of each other ("…while it is energized?" vs "…after it is de-energized?" scored 0.943). Similarity hits are off by default (`FM_SEMANTIC_CACHE`). When on, a hit must also have the same numbers, the same negation/contrast words and ≥ 0.8 word overlap; 17 contrast pairs are tested. |
| Abstain threshold calibrated per reranker | Rerank scores are not probabilities and differ by model: MiniLM 0.0025, bge-reranker-base 0.0251 (tuned on the real golden set; see the caveats in RESULTS). |
| Rule-based router | Costs microseconds; an LLM classifier would cost more than it saves. Decisions are logged for later training. |
| Guardrails in layers | A regex filter catches common injection phrasings (15/15 attacks, 0/15 false blocks on the test suite, which is small). The real defences are context isolation in the prompt, citation validation and abstaining. |
| Fallbacks | Large model fails → small model → sources only. No internet → offline embedder, reranker and extractive answerer, so tests and CI always run. |
| Public demo mode | `FM_PUBLIC_DEMO=true` stores questions only as SHA-256, hides the query log, fixes the production mode with abstain, and caps LLM-backed requests per day (cache hits are free) and questions per session. |
| Evaluation in CI | Every push runs the golden set with **offline stand-in models** (hashing embedder, lexical reranker, extractive answerer). It catches pipeline regressions; it does not measure real-model quality, which is measured separately (below). |

## Results

Measured on 1527 chunks from public DOE and OSHA manuals with a 56-question golden set (46 answerable, 10 unanswerable including 6 near-domain traps), on a CPU-only laptop with Groq gpt-oss. Full details and known weaknesses are in [docs/RESULTS.md](docs/RESULTS.md); the raw metrics are in [eval/results/real_run_2026-12-04.json](eval/results/real_run_2026-12-04.json).

| Mode | Hit@5 | MRR | Faithfulness | p95 latency | Cost / 100 queries |
|---|---|---|---|---|---|
| Dense only (naive RAG) | 0.826 | 0.722 | – | ~0.04 s (retrieval) | – |
| Hybrid | 0.848 | 0.697 | – | ~0.04 s (retrieval) | – |
| Hybrid + rerank (ForgeMind) | 0.891 | 0.804 | 0.941 | 8.7 s (end to end) | ~$0.025 (estimated) |

Caveats:
- Faithfulness and cost are measured end to end only for the production mode.
- Faithfulness comes from an LLM judge (gpt-oss-120b) that has not been checked against human labels.
- Cost uses placeholder list prices in `forgemind/llm/pricing.py`; actual spend on the Groq free tier was $0.
- p95 includes free-tier rate-limit retries.
- Abstention accuracy is 0.929. The threshold was tuned on these same questions; leave-one-out accuracy is 0.893.
- The questions were written by an LLM assistant that had read the chunks (45% of a question's content words appear in its gold chunk).
- **Held-out check:** 25 Hinglish plant-floor questions were written without access to the indexed text. With the English-only models, hybrid + rerank Hit@5 was 0.45, and 19 of 20 answerable questions were refused. The pipeline now translates Hinglish or Hindi questions before retrieval: Hit@5 rises to 0.75 and abstention accuracy from 0.24 to 0.80, with no change on the English set. This set has now been inspected, so final claims need a fresh one. See [docs/RESULTS.md](docs/RESULTS.md#5-hinglish-fix).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                     # add GROQ_API_KEY (free at console.groq.com)
python scripts/download_manuals.py                       # DOE manuals into data/raw (SHA-256 verified)
python scripts/build_index.py                            # without data/raw it falls back to data/sample_docs
streamlit run ui/app.py                                  # UI at http://localhost:8501
uvicorn forgemind.api.main:app --port 8000               # API docs at http://localhost:8000/docs
python eval/run_eval.py                                  # evaluation + ablation report (sample docs)
python eval/run_eval.py --golden eval/golden_real.jsonl --delay 3   # real-manual golden set (needs data/raw + Groq)
#   free tier: add --skip-cache-eval --stop-on-quota, then rerun with --resume after the daily quota resets
pytest -q
```

No API key? Without `GROQ_API_KEY` the app runs everything with an offline extractive stand-in.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Loaded models, docs folder, index size, skipped documents, abstain threshold |
| POST | `/ask` | `{"query": "...", "mode": "hybrid_rerank"}` → answer, citations, latency, cost |
| POST | `/ask/stream` | Same, as Server-Sent Events (tokens as they are generated) |
| POST | `/ask/image` | Multipart image (≤ 5 MB, validated) + optional query → defect + SOP answer |
| POST | `/feedback` | Thumbs up/down for a `request_id` |
| GET | `/metrics` | p50/p95 latency, cache hit rate, cost, model mix |

### MCP server (v2)

`python -m forgemind.mcp_server` serves the maintenance tools over stdio to MCP clients such as Claude Code and Claude Desktop: `search_manuals`, `lookup_maintenance_logs`, `detect_defect`, `get_work_order` and `draft_work_order` (drafts only; a person confirms them in the UI or API). Setup, client configs and examples are in [docs/MCP.md](docs/MCP.md).

## Project structure

```
forgemind/
  ingest/        PDF/Markdown/CSV loaders, structure-aware chunker
  retrieval/     embeddings, BM25 + dense indexes, reranker, hybrid retriever
  llm/           OpenAI-compatible client (Groq/Gemini/OpenAI) + offline model, prompts, pricing
  agent/         pipeline, router, answer cache, guardrails, demo limits, defect tool
  observability/ SQLite request tracker
  api/           FastAPI service
  tools/         v2 typed tools (search, logs, defect, work orders) shared by agent, API and MCP
  agent_graph/   v2 LangGraph troubleshooting agent and session service
  mcp_server.py  v2 MCP server (stdio) over the tools
ui/              Streamlit chat + live metrics + evaluation + troubleshoot (agent) tabs
eval/            golden sets, evaluation and ablation runner, CI thresholds, committed results
scripts/         manual downloader, index builder, synthetic log generator, ONNX export helper
```

## Data

The documents in `data/sample_docs` were written for the demo. The real corpus is the public DOE sourcebooks (`python scripts/download_manuals.py`) plus OSHA 3120, which must be added by hand because osha.gov blocks scripted downloads (see `data/README.md`). A document that cannot be read (corrupt, encrypted, scanned without text) is skipped with a warning and listed in `data/index/meta.json` and `/health`. The maintenance logs are synthetic and labelled as such. No confidential company data is used.

## Deploy (Hugging Face Spaces)

1. Create a Docker Space and push this repo. Add `GROQ_API_KEY` as a secret.
2. Add `data/raw/osha_3120_lockout.pdf` to the Space repo (git lfs); the build verifies its SHA-256.
3. The Docker build downloads and verifies the DOE manuals, builds the index, bakes the evaluated models (bge-small + MiniLM) and sets `FM_PUBLIC_DEMO=true`. The Streamlit app is served on port 7860.

The free Groq tier allows roughly 100–150 answers per day on gpt-oss-20b (200k tokens/day), so keep `FM_DEMO_MAX_REQUESTS_PER_DAY` at or below 150.
