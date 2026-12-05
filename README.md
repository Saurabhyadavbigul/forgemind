# ForgeMind – AI Maintenance Copilot for Steel Plants

ForgeMind answers steel-plant maintenance questions from equipment manuals and SOPs, with page-level citations. An engineer can type a problem ("conveyor motor is overheating") or upload a photo of a strip surface; a defect model identifies the defect and the system retrieves the matching procedure. Every request is measured for quality, latency and cost.

**Live demo:** _add link_ · **Demo video:** _add link_

## Architecture

```
query / image
   │
   ├─ Input guardrails ── injection or invalid → blocked
   ├─ Defect tool (ONNX segmentation model) → defect label → SOP query
   ├─ Semantic cache ── hit → answer in < 5 ms, $0
   ├─ Router ── small model (simple) | large model (reasoning / image)
   ├─ Query rewrite (short, vague queries only)
   ├─ Hybrid retrieval: BM25 + bge dense vectors → RRF fusion
   ├─ Cross-encoder rerank → diversity cap → top 5
   ├─ Abstain if rerank confidence < threshold ("not in the manuals")
   ├─ LLM answer, streamed, with [n] citations → citation validation
   └─ Metrics: stage latency, tokens, cost, feedback → SQLite → dashboard
```

## Key engineering decisions

| Decision | Why |
|---|---|
| Hybrid BM25 + dense with Reciprocal Rank Fusion | Manuals mix exact codes ("NPSH", "2x peak") that BM25 finds and paraphrases ("too hot") that embeddings find. RRF fuses by rank, so no score calibration is needed. |
| Cross-encoder rerank on ~30 candidates only | Precise but expensive; running it on candidates instead of the corpus keeps it to tens of ms. |
| Structure-aware chunking with contextual headers | Chunks never cross section boundaries; each chunk is prefixed with "title \| section" so short steps stay retrievable. |
| Diversity cap (max 2 chunks per section) | Stops near-duplicate chunks (e.g. similar log rows) from filling the context window. Raised Hit@5 from 0.81 to 0.94 (measured on the sample set with offline models, not on real data). |
| BM25 as a sparse CSR matrix, dense search with `argpartition` | Query cost O(posting lists) and O(N) top-k instead of a full sort; no vector DB needed below ~10^5 chunks. |
| Semantic cache with exact + cosine levels, TTL, LRU | Repeat questions skip retrieval and the LLM. High threshold (0.92) because a wrong hit is worse than a miss. |
| Rule-based router | Costs microseconds; an LLM classifier would cost more than it saves. Decisions are logged for later training. |
| Abstain on low rerank confidence + citation validation | The system says "not in the manuals" instead of guessing; invalid citation numbers are stripped. |
| Fallbacks everywhere | Large model fails → small model → sources only. No internet → offline embedder, reranker and extractive answerer, so tests and CI always run. |
| Evaluation as a CI gate | Every push runs the golden set; the build fails if Hit@5, MRR, faithfulness or abstention accuracy drop below thresholds. |

## Results

Measured on 1527 chunks from public DOE and OSHA manuals with a 56-question golden set (46 answerable, 10 unanswerable including 6 near-domain traps), on a CPU-only laptop with Groq gpt-oss. Full details, the threshold calibration and known weaknesses are in [docs/RESULTS.md](docs/RESULTS.md).

| Mode | Hit@5 | MRR | Faithfulness | p95 latency | Cost / 100 queries |
|---|---|---|---|---|---|
| Dense only (naive RAG) | 0.826 | 0.722 | – | ~0.04 s (retrieval) | – |
| Hybrid | 0.848 | 0.697 | – | ~0.04 s (retrieval) | – |
| Hybrid + rerank (ForgeMind) | 0.891 | 0.804 | 0.941 | 8.7 s (end to end) | $0.025 |

Faithfulness and cost are measured end to end only for the production mode. Abstention accuracy is 0.929.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                     # add GROQ_API_KEY (free at console.groq.com)
python scripts/build_index.py
streamlit run ui/app.py                                  # UI at http://localhost:8501
uvicorn forgemind.api.main:app --port 8000               # API docs at http://localhost:8000/docs
python eval/run_eval.py                                  # evaluation + ablation report
python eval/run_eval.py --golden eval/golden_real.jsonl --delay 3   # real-manual golden set (needs data/raw + Groq)
#   free tier: add --skip-cache-eval --stop-on-quota, then rerun with --resume after the daily quota resets
pytest -q
```

No API key? Set `FM_LLM_PROVIDER=offline` to run everything with an extractive stand-in.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Loaded models and index size |
| POST | `/ask` | `{"query": "...", "mode": "hybrid_rerank"}` → answer, citations, latency, cost |
| POST | `/ask/stream` | Same, as Server-Sent Events (tokens as they are generated) |
| POST | `/ask/image` | Multipart image (+ optional query) → defect + SOP answer |
| POST | `/feedback` | Thumbs up/down for a `request_id` |
| GET | `/metrics` | p50/p95 latency, cache hit rate, cost, model mix |

## Project structure

```
forgemind/
  ingest/        PDF/Markdown/CSV loaders, structure-aware chunker
  retrieval/     embeddings, BM25 + dense indexes, reranker, hybrid retriever
  llm/           OpenAI-compatible client (Groq/Gemini/OpenAI) + offline model, prompts, pricing
  agent/         pipeline, router, semantic cache, guardrails, defect tool
  observability/ SQLite request tracker
  api/           FastAPI service
ui/              Streamlit chat + live metrics + evaluation tabs
eval/            golden set, evaluation and ablation runner, CI thresholds
scripts/         index builder, synthetic log generator, ONNX export helper
```

## Data

Sample documents in `data/sample_docs` are written for the demo. For real use, download public manuals (see `data/README.md`) into `data/raw` and set `FM_DOCS_DIR=data/raw`. Maintenance logs are synthetic and labelled as such. No confidential company data is used.

## Deploy (Hugging Face Spaces)

Create a Docker Space, push this repo, and add `GROQ_API_KEY` as a secret. The Dockerfile serves the Streamlit app on port 7860.
