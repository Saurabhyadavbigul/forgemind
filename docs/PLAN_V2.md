# ForgeMind v2 plan

Status: planning only (step 1 of 8). Branch: `feature/v2`. Rollback point: tag `v1.0` (commit `934a97f`).
`main` stays frozen for the v1 evaluation runs; v2 is merged only in step 8.

## Goal

Turn the v1 single-shot RAG pipeline into a small tool-using agent without breaking v1:

- a typed **tools layer** over the existing pipeline (manual search, maintenance-log lookup, defect detection, work-order drafting);
- a **LangGraph agent** that plans with tool calls and stops for a human before any work order is confirmed;
- a pluggable **VectorStore** (numpy default, Qdrant optional) with a benchmark;
- an **MCP server** that exposes the same tools to MCP clients;
- **voice input** (Groq Whisper);
- **OpenTelemetry tracing** and an **agent evaluation**.

Non-goals for v2:

- no autonomous action on plant systems; a work order is a local draft until a human confirms it;
- no new embedding or reranker model, and no change to v1 thresholds;
- no change to the v1 golden sets.

## 1. Dependency check (done on 2026-12-05)

Checked in a throwaway Python 3.11.9 venv on Windows 11 with `pip install --dry-run`, using a freeze of the current `.venv` as constraints. The new packages were then installed in that throwaway venv only and smoke-tested. The project `.venv` is unchanged.

| Package | Chosen pin | Latest seen | Notes |
|---|---|---|---|
| langgraph | `1.2.25` | 1.2.25 | Pulls langchain-core 1.9.1, langgraph-checkpoint 4.3.2, langsmith 0.16.8. `StateGraph` import OK. |
| mcp (official Python SDK) | `2.3.0` | 2.3.0 | **Major v2**: `FastMCP` was renamed `MCPServer` (`from mcp.server import MCPServer`); `mcp.server.fastmcp` no longer exists. Most tutorials show v1 code. Pulls pywin32, cryptography, pyjwt, sse-starlette. |
| qdrant-client | `1.20.0` | 1.20.0 | Local embedded mode (`QdrantClient(path=...)`) works on Windows: create, upsert and query were smoke-tested. Pulls grpcio 1.86.0 (wheel exists for win_amd64 and Linux). |
| opentelemetry-sdk | `1.45.3` | 1.46.1 | Pinned to match the installed `opentelemetry-api 1.45.3` (required by fastapi), so nothing already installed moves. |
| opentelemetry-exporter-otlp-proto-http | `1.45.3` | 1.46.1 | HTTP exporter only. The gRPC exporter is not needed. |
| openinference-instrumentation-langchain | **not used** | 0.1.91 | Resolves fine, but it hooks LangChain callbacks. Our LLM calls go through `forgemind.llm.client`, not LangChain chat models, so it would capture graph nodes only and add dependencies. Manual spans with OTel GenAI semantic-convention attribute names cover it. Revisit if we ever switch to LangChain models. |
| langchain-groq | **not used** | 1.2.1 | Not needed: tool calling goes through our own OpenAI-compatible client, which keeps retries, quota handling and cost tracking in one place. |

Conflicts: the dry run resolved with **no change** to any pinned or installed package. Unchanged: numpy 2.4.6, pydantic 2.14.4, fastapi 0.165.1, starlette 1.10.0, httpx 0.29.0, anyio 4.16.0, protobuf 7.36.2, torch 2.15.0, transformers 5.26.0, sentence-transformers 6.3.0.

### Groq models on this key (one `GET /models`, 2026-12-05)

| Model | Use in v2 | Tool calling (Groq docs) |
|---|---|---|
| `openai/gpt-oss-20b` | agent planner / tool caller (small) | yes; **no parallel tool calls** |
| `openai/gpt-oss-120b` | final answer for hard questions (large, as in v1) | yes; no parallel tool calls |
| `qwen/qwen3.8-27b` (preview) | judge (as in v1 eval); fallback tool caller | yes; parallel supported; preview, may change |
| `whisper-large-v3-turbo` | voice transcription (default, faster) | n/a |
| `whisper-large-v3` | voice fallback (more accurate for Hindi) | n/a |
| `meta-llama/llama-prompt-guard-2-22m` / `86m` | optional later: second injection check | n/a |

Also listed but unused: allam-2-7b, gpt-oss-safeguard-20b, orpheus TTS models.

Consequence: the graph must call tools **one at a time** (`parallel_tool_calls=false`); gpt-oss does not support parallel calls.

### Pins to add (in the step that first needs them, not now)

```
langgraph==1.2.25                              # step 4
mcp==2.3.0                                     # step 6
qdrant-client==1.20.0                          # step 2
opentelemetry-sdk==1.45.3                      # step 8
opentelemetry-exporter-otlp-proto-http==1.45.3 # step 8
```

Each package goes into `requirements-ci.txt`, because tests import it. `langsmith` arrives with langchain-core. It sends nothing unless `LANGSMITH_TRACING` is set; we never set it, and a test asserts that it is unset in the API process.

## 2. Target architecture

```
                         +------------------------------ clients ------------------------------+
                         |  Streamlit UI (v1 Ask tab | v2 Agent tab | mic)   MCP client (stdio) |
                         +-------------+---------------------------+---------------+-----------+
                                       | HTTP                      |               | stdio
                         +-------------v---------------------------+--+   +--------v-----------+
                         |            FastAPI  (forgemind/api)        |   |  MCP server        |
                         |  v1: /ask /ask/stream /ask/image  (frozen) |   |  forgemind/mcp/    |
                         |  v2: /agent /agent/stream /agent/confirm   |   |  MCPServer(...)    |
                         |      /work_orders /voice/transcribe        |   +--------+-----------+
                         +------+---------------------+---------------+            |
                                |                     |                            |
                 v1 path        |                     | v2 path                    |
       +------------------------v---+     +-----------v--------------------+      |
       |  ForgeMind pipeline (v1)   |     |  LangGraph agent               |      |
       |  guard>cache>route>lang>   |     |  forgemind/agent_graph/        |      |
       |  retrieve>rewrite>abstain> |     |  guard -> plan(LLM+tools) <-+  |      |
       |  generate>cite>cache       |     |        -> tools ------------+  |      |
       +---------+------------------+     |        -> answer -> draft WO   |      |
                 |  reused, unchanged     |        -> interrupt(human)     |      |
                 |                        +-----------+--------------------+      |
                 |                                    | calls only typed tools    |
       +---------v------------------------------------v---------------------------v-----+
       |                        Tools layer  (forgemind/tools/)                          |
       |  search_manuals | lookup_maintenance_logs | detect_defect | draft_work_order    |
       |  answer_from_manuals (wraps v1 pipeline)   | get_work_order                     |
       |  Pydantic in/out schemas, no LLM inside except answer_from_manuals              |
       +----+---------------------+-------------------+---------------------+------------+
            |                     |                   |                     |
   +--------v---------+  +--------v-------+  +--------v---------+  +--------v---------+
   | Retriever (v1)   |  | Log store      |  | DefectDetector   |  | WorkOrder store  |
   | BM25 + dense     |  | sample CSV     |  | (v1, ONNX opt.)  |  | SQLite, drafts   |
   | RRF + rerank     |  | (synthetic)    |  +------------------+  +------------------+
   |   |              |  +----------------+
   |   v              |
   | VectorStore      |  numpy (default, = v1 DenseIndex) | qdrant (local path or URL)
   +------------------+

   Cross-cutting: Translator (v1), guardrails (v1), DailyLimiter (v1), Tracker sqlite (v1),
                  OpenTelemetry spans (v2: console / JSONL file / OTLP-HTTP if configured)
   Voice: mic/audio file -> /voice/transcribe (Groq Whisper) -> text -> /agent (same path as typed text)
```

Reuse rules:

- The agent never re-implements retrieval, translation, guardrails or citation checks. It calls the tools, and the tools call the v1 objects that `ForgeMind.from_settings()` builds.
- `ForgeMind.stream()` and `/ask*` are not edited, except for the optional VectorStore injection in step 2, which is behaviour-preserving.
- The MCP server and the API share one tools registry (`forgemind/tools/registry.py`), so a tool is defined once.

## 3. Interfaces

### 3.1 VectorStore (`forgemind/retrieval/vector_store.py`)

```python
class VectorStore(Protocol):
    name: str                                       # "numpy" | "qdrant"
    def __len__(self) -> int: ...
    def search(self, query_vec: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """(chunk indices int64, cosine scores float32), best first. Same contract as DenseIndex.search."""
    def build(self, vectors: np.ndarray) -> None:  # replace all vectors; row i == chunk i
    def close(self) -> None: ...

class NumpyStore(VectorStore)      # wraps the existing DenseIndex; reads/writes data/index/dense.npy (unchanged)
class QdrantStore(VectorStore)     # collection "forgemind_chunks", point id = chunk index, payload {chunk_id, doc_id}
                                   # local: data/index/qdrant/ ; remote: FM_QDRANT_URL ; search uses exact=True
def build_vector_store(kind: str, index_dir: Path, dim: int) -> VectorStore
```

- `KnowledgeBase.dense` keeps its type contract: anything with `.search(vec, k)`, so `Retriever` is untouched.
- The Qdrant store is filled from `dense.npy`, not by re-embedding, so both stores hold identical vectors.
- `meta.json` gains an optional `"vector_store"` key. Old indexes without it load as numpy.

### 3.2 Tools (`forgemind/tools/`)

All schemas are Pydantic v2 models. Each tool is a plain function `(ctx: ToolContext, inp: XInput) -> XOutput`. `ToolContext` holds the ForgeMind instance, the settings and the request id.

```python
class Passage(BaseModel):
    n: int                       # 1-based number used for [n] citations
    chunk_id: str
    citation: str                # Chunk.citation()
    text: str
    score: float

class SearchManualsInput(BaseModel):
    query: str = Field(min_length=3, max_length=500)
    k: int = Field(5, ge=1, le=8)
class SearchManualsOutput(BaseModel):
    passages: list[Passage]
    confidence: float | None     # top rerank score (v1 semantics)
    below_threshold: bool        # confidence < configured min_relevance (v1 abstain rule)
    language: Literal["en", "hinglish", "hi"]
    searched_as: list[str]       # [english, original] when translated (v1 search_queries)

class LogLookupInput(BaseModel):
    equipment: str | None = Field(None, max_length=80)
    symptom: str | None = Field(None, max_length=200)
    limit: int = Field(5, ge=1, le=20)
class LogRecord(BaseModel):
    log_id: str; date: date; equipment: str; area: str; symptom: str
    root_cause: str; action: str; downtime_hours: float; note: str
class LogLookupOutput(BaseModel):
    records: list[LogRecord]
    total_matches: int
    synthetic: bool = True       # the bundled logs are synthetic demo data; the agent must say so

class DefectInput(BaseModel):
    image_b64: str | None = None          # <= 5 MB decoded, same check as /ask/image
    defect_label: str | None = None       # user-supplied label when no model is installed
class DefectOutput(BaseModel):
    available: bool                        # False when no ONNX model is installed
    label: str | None
    area_pct: float | None
    query_hint: str | None                 # v1 defect_query(label)

class AnswerInput(BaseModel):              # wraps ForgeMind.ask: the whole v1 path, cache included
    question: str = Field(min_length=1, max_length=1000)
class AnswerOutput(BaseModel):
    text: str
    citations: list[dict]
    route: str
    abstained: bool
    language: str
    translated_query: str | None

class WorkOrderDraftInput(BaseModel):
    equipment: str = Field(max_length=80)
    area: str | None = Field(None, max_length=80)
    symptom: str = Field(max_length=300)
    priority: Literal["low", "medium", "high", "critical"]
    steps: list[str] = Field(min_length=1, max_length=12)
    safety_steps: list[str] = Field(default_factory=list, max_length=6)
    parts: list[str] = Field(default_factory=list, max_length=10)
    citation_chunk_ids: list[str] = Field(min_length=1)   # must be chunks returned earlier in this run
    defect_label: str | None = None
class WorkOrderDraftOutput(BaseModel):
    work_order: WorkOrder
    needs_confirmation: Literal[True] = True
```

### 3.3 WorkOrder (`forgemind/tools/work_orders.py`, SQLite `data/work_orders.sqlite`, gitignored)

```python
class WorkOrder(BaseModel):
    id: str                              # "WO-<yyyymmdd>-<6 hex>"
    created_at: datetime
    status: Literal["draft", "confirmed", "rejected"] = "draft"
    equipment: str
    area: str | None
    symptom: str
    priority: Literal["low", "medium", "high", "critical"]
    lockout_required: bool               # True if any safety step or cited chunk mentions isolation/lockout
    safety_steps: list[str]
    steps: list[str]
    parts: list[str]
    citations: list[dict]                # {chunk_id, citation}; validated against the run's evidence
    defect_label: str | None
    language: str                        # language of the original request
    request_id: str                      # links to the tracker row and the trace
    confirmed_by: str | None = None      # free-text name entered by the human; None until confirmed
    confirmed_at: datetime | None = None
```

Validation rules, enforced in code and not in the prompt:

- every `citation_chunk_id` must be in the run's retrieved evidence;
- `lockout_required` is computed, never taken from the LLM;
- a draft can only move to `confirmed` or `rejected` through `/agent/confirm`.

### 3.4 Agent state (LangGraph, `forgemind/agent_graph/state.py`)

```python
class AgentState(TypedDict):
    request_id: str
    thread_id: str
    query: str                         # original text (typed or transcribed)
    language: str
    english: str | None                # v1 Translator output
    image_b64: str | None
    messages: Annotated[list[dict], add_messages_like]   # OpenAI-format chat incl. tool calls/results
    evidence: dict[str, Passage]       # chunk_id -> passage, everything any tool returned this run
    tool_trace: list[ToolCallRecord]   # {tool, input, output_summary, ms, error}
    defect: DefectOutput | None
    answer: str | None
    citations: list[dict]
    work_order: WorkOrder | None
    needs_confirmation: bool
    llm_calls: int                     # budget counters
    tool_calls: int
    stop_reason: Literal["answered", "abstained", "blocked", "budget", "error", "awaiting_confirmation"] | None
```

Graph: `guard` → `plan` ⇄ `tools` → `answer` → `maybe_draft` → `interrupt` / `END`.

- `guard`: v1 `check_input` plus the daily limiter.
- `plan`: gpt-oss-20b with tool schemas, `parallel_tool_calls=false`.
- `answer`: v1 answer prompt and `validate_citations` over the evidence.
- `maybe_draft`: only if the user asked for a work order, or the planner called `draft_work_order`.
- `interrupt`: LangGraph `interrupt()` waits for the human.

Budgets: max 4 tool calls and 5 LLM calls per run. When a budget runs out, the graph answers from the evidence so far or abstains with v1's refusal sentence.

Checkpointer: the in-memory `MemorySaver`, keyed by `thread_id`, with a TTL sweep. No new checkpoint dependency is added.

### 3.5 API endpoints (added; v1 endpoints unchanged)

| Method | Path | Request | Response |
|---|---|---|---|
| POST | `/agent` | `{query, thread_id?, image_b64?, defect_label?}` | `{thread_id, request_id, answer, citations, tool_trace, work_order?, needs_confirmation, stop_reason, usage, latency_ms}` |
| POST | `/agent/stream` | same | SSE: `node`, `tool_call`, `tool_result`, `token`, `interrupt`, `done` |
| POST | `/agent/confirm` | `{thread_id, work_order_id, approve: bool, confirmed_by}` | `{work_order}` (status confirmed or rejected) |
| GET | `/work_orders` | `?status=&limit=` | `[WorkOrder]` |
| GET | `/work_orders/{id}` | | `WorkOrder` |
| POST | `/voice/transcribe` | multipart `audio` (≤ 10 MB, ≤ 60 s) | `{text, language, duration_s, model}` |
| GET | `/health` | | v1 fields plus `vector_store`, `agent: bool`, `voice: bool` (additive) |

When `FM_PUBLIC_DEMO=true`: `/work_orders` is limited to the current session's thread ids, and voice counts against the same daily limiter.

## 4. Rules for every step

1. **Tests:**
   - all existing tests pass (116 at v1.0) plus the step's new tests;
   - the offline CI gate passes: `FM_EMBEDDER=hashing FM_RERANKER=lexical FM_LLM_PROVIDER=offline python eval/run_eval.py --gate`;
   - `pytest -q` runs offline with no network.
2. **v1 behaviour is frozen:**
   - `/ask`, `/ask/stream` and `/ask/image` return the same fields for the same input;
   - the offline-gate retrieval metrics must equal the v1.0 numbers exactly. Step 2 adds a test that records them from the `v1.0` tag and compares them.
   - No change to `config.py` defaults, to thresholds in `eval/thresholds.json`, or to `PROMPT_VERSION`.
3. **Index format is backward compatible:**
   - `chunks.jsonl`, `dense.npy`, the BM25 files and `meta.json` keep their schema;
   - new data goes in new files or folders (`data/index/qdrant/`) or new optional `meta.json` keys;
   - a v1.0 index must load on v2 without a rebuild, and a test checks this.
4. **Live Groq calls are capped per step** (table in section 6):
   - every live script takes `--max-live N` and checkpoints, as in v1;
   - no live calls on a day the v1 golden eval is running;
   - unit tests use a fake LLM or the offline LLM only.
5. **One commit per step** on `feature/v2`, pushed. The message says the step number. Never commit `.env`, `eval/reports/`, PDFs, `docs/RESUME_ENTRY.md` or `eval/final_test.txt`, and never read `eval/final_test.txt`.
6. **Honest docs:** every number in README or RESULTS comes from a saved file in `eval/results/` with its date. Anything not measured is labelled as not measured.
7. **Data separation:**
   - agent eval tasks are new and written before tuning;
   - nothing is tuned on `golden_heldout.jsonl` or `final_test.txt`.

## 5. Steps

### Step 2: VectorStore and benchmark

- **Files:**
  - add `forgemind/retrieval/vector_store.py` and `scripts/bench_vector_store.py`;
  - change `knowledge_base.py` (build or load the store by setting, default numpy), `config.py` (`FM_VECTOR_STORE=numpy`, `FM_QDRANT_URL` empty, `FM_QDRANT_PATH=data/index/qdrant`) and `.env.example`;
  - add `requirements-ci.txt` +qdrant-client.
- **Tests (`tests/test_vector_store.py`):**
  - NumpyStore equals DenseIndex on random vectors;
  - QdrantStore (local temp path) returns the same top-k ids as numpy on the hashing index, comparing ordered ids and treating score ties within 1e-6 as equal;
  - a v1.0-format index folder loads with no `vector_store` key;
  - the offline-gate metrics with `FM_VECTOR_STORE=qdrant` equal the numpy ones.
- **Benchmark:**
  - real bge index, 1,527 chunks, CPU;
  - numpy vs Qdrant local, over 92 golden_real queries × 5 repeats;
  - reports p50/p95 search latency, build time, disk size, and Hit@5/MRR. These must be identical; any difference is a bug, not a result.
  - Saved to `eval/results/vector_store_<date>.json` with a RESULTS section.
  - Expected honest result: at 1.5k vectors numpy is as fast or faster. Qdrant is justified by filtering, persistence and scale, not by speed, and the docs say so.
- **Acceptance:**
  - default behaviour is byte-identical;
  - Qdrant passes the parity tests;
  - the benchmark JSON is committed.
- **Risks:**
  - Qdrant local mode takes a **file lock**: the API and Streamlit cannot open the same local path at once. Default stays numpy; for multi-process use, document `FM_QDRANT_URL` with the Docker `qdrant/qdrant` image.
  - Windows paths with spaces (the user folder has a double space): use `Path`, never string concatenation, and pass `path=str(Path(...))`.
  - Approximate search could change rankings: use `exact=True`.
  - grpcio wheel size grows the Docker image; acceptable, and noted.
- **Live calls: 0.**

### Step 3: tools layer

- **Files:**
  - add `forgemind/tools/{__init__,schemas,context,search,logs,defect,answer,work_orders,registry}.py`;
  - `registry.py` maps name → (fn, input model, output model, description) and exports OpenAI-format tool JSON schemas from the Pydantic models.
- **Tests (`tests/test_tools.py`):**
  - each tool on the sample index;
  - schema validation errors are returned as tool errors, not raised;
  - `search_manuals` equals `Retriever.retrieve` for the same query;
  - Hinglish input searches `[english, original]`;
  - log lookup filters and sets `synthetic=True`;
  - a work-order draft is rejected when it cites an unseen chunk;
  - `lockout_required` is computed;
  - the store is created under `tmp_path`;
  - the exported JSON schemas are valid for Groq: no `$ref`, objects only.
- **Acceptance:**
  - tools are pure (no global state except the stores);
  - the v1 pipeline is untouched;
  - offline gate unchanged.
- **Risks:**
  - Pydantic JSON schemas contain `$defs`/`$ref` that some tool-call parsers reject: flatten them in `registry.py` and test this.
  - The SQLite file is locked on Windows if a connection stays open: one short-lived connection per call, closed in `finally`.
- **Live calls: 0.**
- **As built** (2026-12-07). These points differ from the interfaces above:
  - `search_manuals` takes optional `source_type` and `equipment_type` filters (from step 2).
  - Each `Passage` carries its `source_type` and `equipment_type`.
  - Evidence numbers `[n]` are per request and stay stable across tool calls (`ToolContext.add_evidence`).
  - `lookup_maintenance_logs` also takes `area`. `synthetic` is read from the CSV's note column, not hard-coded. Log rows are added to the evidence, so a work order can cite them.
  - New `get_work_order` tool.
  - Confirmation is `WorkOrderStore.decide(id, approve, confirmed_by)`. It is a store method, not a tool, so no LLM or MCP client can confirm an order.
  - Exports: `export_json` and `export_pdf`. The PDF uses PyMuPDF `Story`, so there is no new dependency. It has a DRAFT banner until confirmed and a LOCKOUT banner when lockout is required. Its built-in fonts cover Latin script only.
  - Registry exposure:
    - `AGENT_TOOLS` = search, logs, defect, draft. The agent writes the answer itself from the evidence.
    - `MCP_TOOLS` = search, logs, answer, draft.
  - New settings: `FM_WORK_ORDERS_DB`, `FM_LOGS_PATH`.

### Step 4: LangGraph agent and API

- **Files:**
  - add `forgemind/agent_graph/{state,nodes,graph,llm_tools}.py`;
  - change `forgemind/llm/client.py`: add `chat_tools(messages, model, tools, tool_choice="auto", parallel_tool_calls=False)`, non-streaming, same retry and quota handling;
  - give the `OfflineLLM` a deterministic scripted tool-calling stand-in so CI runs the graph;
  - change `forgemind/api/main.py`: new endpoints only;
  - add `requirements-ci.txt` +langgraph.
- **Tests (`tests/test_agent_graph.py`, fake LLM with scripted tool calls):**
  - a happy path (search → answer with valid citations);
  - abstain when evidence is below threshold;
  - blocked by the guardrail before any LLM call;
  - the budget stop;
  - a hallucinated tool name or bad args becomes an error result, and the agent continues;
  - a work-order request ends in `awaiting_confirmation`, `/agent/confirm` approves, and the status is confirmed;
  - a reject path;
  - the thread resumes by `thread_id`;
  - `/ask` responses are unchanged (snapshot test against v1 fields);
  - API tests use FastAPI `TestClient`.
- **Acceptance:**
  - all of the above pass offline;
  - a live smoke run of 10 questions completes and is saved to `eval/reports/` (not committed).
- **Risks:**
  - gpt-oss sometimes emits malformed tool JSON: validate it, return the error to the model once, then fall back to `answer_from_manuals`.
  - Groq has no parallel calls on gpt-oss: enforce it serially.
  - Quota: hard budgets per run, plus the v1 `QuotaExceeded` stop.
  - CPU latency: rerank is about 1.7 s per search, so cap searches at 2 per run.
  - LangGraph API churn: pin 1.2.25 and keep graph code in one module.
- **Live calls: ≤ 40 chat calls** (10 runs × ≤ 4).

- **As built, step 4a, offline only** (2026-12-07). No live LLM calls were made.
  - **Graph:** `intake → agent ⇄ tools | clarify → finalize → await_decision`, plus `fallback`.
    - Each agent turn is one LLM call that does one of three things: call one tool, call `ask_user` (at most 2, via `interrupt`), or answer.
    - A drafted work order stops at `await_decision`, another `interrupt`. Only `POST /agent/{id}/decide`, from a human, resumes it.
  - **Limits per session:**
    - 5 LLM calls, counting translations inside tools;
    - 4 tool calls and 2 searches;
    - 2 clarifying questions;
    - 20k tokens.
    - A third search returns a tool error and the agent continues. Any other exceeded limit, or an LLM error, falls back to the v1 `/ask` pipeline; a drafted work order still waits for the human.
  - **Answer check** (`keep_cited`), applied in code:
    - citations to evidence not returned in this session are removed;
    - list items and sentences without a valid citation are dropped and reported in `dropped`;
    - an answer with no valid citation becomes the v1 refusal;
    - v1's abstain rule also applies: if every search scored below the calibrated threshold and no log row matched, the answer is a refusal.
  - **Sessions:**
    - LangGraph `SqliteSaver` (`langgraph-checkpoint-sqlite` 3.1.3, a new dependency), file `FM_AGENT_DB`. Sessions survive a restart.
    - On a public demo, `InMemorySaver` is used instead, so no question text is written to disk.
    - Each `/agent/start` and each `/reply` takes one unit of the `/ask` daily demo limiter. When the limit is reached, start returns `limited` and reply returns 429.
  - **API:**
    - `POST /agent/start`
    - `POST /agent/{id}/reply`
    - `GET /agent/{id}`
    - `POST /agent/{id}/decide` (requires `confirmed_by`)
    - `GET /agent/{id}/work_order.json` and `GET /agent/{id}/work_order.pdf`
  - **LLM client:** `chat()` makes non-streamed tool calls with `parallel_tool_calls=false` and the same retry and quota handling as `stream()`. `OfflineLLM.chat` is a scripted stand-in (search once, then answer extractively), so the graph runs in CI.
  - **Known limit:** near-domain traps that pass the threshold, such as car engine oil (MiniLM 0.0063 > 0.0025), are answered unless the model refuses. This is the same as v1.
  - **Live smoke:** `python scripts/agent_smoke.py --max-live 40`. It runs 6 problems with a hard call counter and reports to `eval/reports/agent_smoke/`. It has not been run yet.

### Step 5: agent UI

- **Files:**
  - change `ui/app.py`: a new "Agent" tab; the v1 tab is unchanged;
  - add `ui/agent_view.py`: tool-trace timeline, evidence with citations, work-order card with Approve/Reject plus a "confirmed by" field, and a work-order list.
- **Tests:**
  - `streamlit.testing.v1.AppTest` smoke test with the offline LLM: the tab renders, a run shows a trace, approve changes status;
  - the v1 tab test still passes.
- **Acceptance:** works offline end to end; a manual check with the live LLM.
- **Risks:**
  - Streamlit reruns re-execute the graph: keep `thread_id` and the result in `st.session_state` and never re-invoke on rerun.
  - Public demo: hide other sessions' work orders.
- **Live calls: ≤ 15** (manual UI check).

- **As built, step 5, offline only** (2026-12-07). No live LLM calls were made.
  - **Differences from the plan above:**
    - the tab is "🛠️ Troubleshoot" (fourth tab, after Evaluation) and the code is in `ui/troubleshoot.py`;
    - there is no work-order list: the tab only shows the work order of the current browser session, so a public demo never shows other sessions' work orders.
  - **Flow:** problem → live step list while the graph runs (`AgentService.stream_start` / `stream_reply`, LangGraph `stream_mode="updates"`) → timeline (understanding, each question and answer, each tool call with its arguments and result summary, draft) → answer → work-order card → human decision.
  - **Work-order card:**
    - DRAFT / CONFIRMED / REJECTED badge;
    - a red LOCKOUT banner when the cited material or a safety step requires isolation;
    - equipment, priority, retrieval confidence, symptom;
    - likely causes with [n] citations and an expandable source list;
    - safety steps, steps, parts and tools, open questions.
  - **Schema additions** (`WorkOrderDraftInput` / `WorkOrder`):
    - `likely_causes`: a cause is kept only if every chunk it cites was returned in this session; otherwise it is dropped with a warning;
    - `open_questions`;
    - `confidence`: the best rerank score of the session's searches;
    - `decision_reason`.
    - The agent prompt is now `agent-v2` and asks for causes and open questions.
  - **Decision rule**, enforced in the store, the service, the API and the UI:
    - Confirm needs a name (`confirmed_by`).
    - Reject needs a reason (≥ 3 characters).
    - `POST /agent/{id}/decide` now takes `{approve, confirmed_by?, reason?}`; a missing name or reason returns 400.
    - JSON and PDF downloads appear after the decision.
  - **Cost and latency:** the tab shows LLM calls / limit, tool calls / limit, searches / limit, tokens (the budget is in the tooltip) and agent working time (`elapsed_ms`). Time waiting for the human is not counted.
  - **Fallback:** when the agent hits a limit or an LLM error, a banner says the plain answer pipeline answered.
  - **Demo limits:** every start and every reply counts toward `FM_DEMO_MAX_QUESTIONS_PER_SESSION`, shared with the Ask tab, and takes one unit of the daily limiter.
  - **Scripted demo LLM:** `FM_AGENT_FAKE_LLM=1` uses `forgemind/agent_graph/fake_llm.py` and never calls an API. It runs: one question → search → logs, or a second search for lockout when none was found → draft (causes, safety steps, open questions, all copied from the returned passages) → a cited answer. That is 5 LLM calls.
  - **Checks:**
    - `tests/test_ui_troubleshoot.py`: helper tests and two AppTest runs with the fake LLM, a full session with a question, a refused confirm without a name, a confirm and downloads, plus the fallback banner;
    - a Playwright screenshot check at 1400 px and 900 px. It found the metric tiles and download buttons truncated on narrow screens; these now wrap.
  - **Not done yet:** the manual check with the live LLM (≤ 15 calls), after the v1 end-to-end eval.

### Step 6: MCP server

- **Files:**
  - add `forgemind/mcp/server.py` (`MCPServer("forgemind")`, registering tools from `tools/registry.py`; stdio transport; `python -m forgemind.mcp.server`) and `docs/MCP.md` (client config example with an absolute venv python path);
  - add `requirements-ci.txt` +mcp.
- **Exposed tools:** `search_manuals`, `lookup_maintenance_logs`, `answer_from_manuals`, `draft_work_order`. `confirm` is **not** exposed: confirmation stays with a human in the UI or API.
- **Tests (`tests/test_mcp_server.py`):**
  - in-process client/server session (SDK memory transport): `list_tools` returns the 4 tools with input schemas, and `call_tool("search_manuals")` returns passages on the sample index;
  - a draft over MCP stays `draft`;
  - nothing is written to stdout except protocol frames.
- **Acceptance:** tests pass, and a manual check with one MCP client lists and calls the tools.
- **Risks:**
  - **mcp 2.x API** differs from v1 tutorials: use `MCPServer` and follow the official v2 migration guide.
  - Any `print()` or library log to stdout corrupts stdio framing: route logging to stderr at startup.
  - Model loading takes about 10 s at startup: load lazily on the first call so the client handshake does not time out.
  - The Windows path with a double space must be quoted in the client JSON config.
- **Live calls: 0** (`answer_from_manuals` is tested offline); **≤ 5** for the optional manual check.

- **As built, step 6** (2026-12-08). No live LLM calls were made.
  - **Differences from the plan above:**
    - The server is `forgemind/mcp_server.py` (`python -m forgemind.mcp_server`), at the owner's request.
    - The exposed tools are, at the owner's request: `search_manuals` (with the `source_type` and `equipment_type` filters), `lookup_maintenance_logs`, `detect_defect` (label only, no image over MCP), `get_work_order` and `draft_work_order`. `answer_from_manuals` is not exposed: MCP clients bring their own model and cite the passages. `MCP_TOOLS` in the registry matches this list.
    - Models load **at startup in a background thread** instead of lazily on the first call. The handshake still returns at once (2.4 s with the real models), the first call waits for the warm-up, and the warm-up time is logged to stderr. On this machine a cold start with the bge models on the HDD took 75.6 s.
    - The test is an **out-of-process stdio** test, not the memory transport: a real Python MCP client starts the server as a subprocess.
  - **Typed I/O:**
    - Tool parameters reuse the Pydantic input models' fields (descriptions, bounds, enums), and `run_tool` validates them again.
    - Outputs are `Annotated[CallToolResult, <OutputModel>]`, which gives an `outputSchema` and validated `structuredContent`, plus a text summary that always carries the citations.
    - Failures are `isError` results with the tool's message.
    - Read-only tools are annotated `readOnlyHint`. `draft_work_order` is not read-only.
  - **Session:** one `ToolContext` per server process, so `[n]` numbers stay stable and a draft can cite only `chunk_id`s returned earlier in the session. Tool calls are serialised.
  - **stdout:** the SDK points fd 1 at stderr while it serves, and model loading also runs under `redirect_stdout(stderr)`. The test records every stdout line that is not JSON-RPC; a negative check with a deliberate `print` showed that this detection works.
  - **Demo limit:** `search_manuals`, the only exposed tool with `calls_llm` (translation), takes one unit of the `/ask` daily limiter on a public demo.
  - **Registered** in this machine's Claude Code (VS Code) with `--scope local`, which writes `~/.claude.json` and nothing in the repo. `claude mcp get forgemind` reported "Connected". Configs for Claude Code and Claude Desktop are in `docs/MCP.md`.
  - **Real-settings smoke over stdio:** run with the owner's index and models. Handshake 2.4 s, warm-up 75.6 s; the English search returned cited DOE passages. This made 0 LLM calls.
  - **Not done yet:** the owner's check from the Claude Code chat. Hinglish queries there make one translation call each.

### Step 7: voice input

- **Files:**
  - add `forgemind/voice.py`: `Transcriber.transcribe(audio: bytes, filename) -> Transcript{text, language, duration_s, model}` via Groq `/audio/transcriptions`, multipart, model `whisper-large-v3-turbo`, fallback `whisper-large-v3`, size and duration limits, offline stub;
  - change `api/main.py` (`/voice/transcribe`), `ui/app.py` (`st.audio_input` in the Agent tab; the transcript is shown and editable before sending), `config.py` (`FM_VOICE_MODEL`, `FM_VOICE_MAX_SECONDS=60`).
- **Behaviour:** the transcript goes through exactly the same path as typed text, including v1 language detection and translation. Devanagari output from Whisper is detected as `hi` and translated.
- **Tests:**
  - fake HTTP transport: multipart fields are correct and the key is never logged;
  - size and duration limit errors;
  - the offline stub;
  - the transcript feeds `/agent` unchanged.
- **Acceptance:** 5 recorded clips (English and Hinglish, recorded by the user) transcribe and answer; results are noted qualitatively, with no accuracy claim (n=5).
- **Risks:**
  - Whisper has separate audio rate limits (audio-seconds per hour): cap the clip length and count against the daily limiter.
  - Hinglish may come back in Devanagari or translated to English: do not force `language`; let v1 detection handle it.
  - Audio formats from the browser (webm/wav): pass them through as-is; Groq accepts both. No ffmpeg dependency.
- **Live calls: ≤ 10 Whisper + ≤ 10 chat.**

### Step 8: agent eval, tracing, docs, merge

- **Tracing:**
  - add `forgemind/observability/tracing.py`:
    - an OTel `TracerProvider`;
    - spans for the API request, each graph node, each tool and each LLM call;
    - GenAI semantic-convention attribute names: `gen_ai.operation.name`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.tool.name`.
  - Query text is not added as an attribute when `hash_queries` is on.
  - Exporters:
    - default: a local JSONL file under `data/traces/` (gitignored);
    - OTLP-HTTP if `FM_OTLP_ENDPOINT` is set (for example a local Jaeger or Phoenix);
    - off with `FM_TRACING=false`.
  - Tracing is a no-op on the v1 path unless enabled.
- **Agent eval:**
  - add `eval/agent_tasks.jsonl`: about 25 new tasks written before any tuning, mixing manual questions, log questions, work-order requests, a few Hinglish questions and 4–5 traps;
  - add `eval/run_agent_eval.py`, which reuses the checkpoint and resume code from `run_eval.py`.
  - Each task specifies the expected tools and the expected outcome (answered / abstained / draft created).
  - Deterministic metrics, no LLM judge:
    - tool-selection accuracy;
    - task success;
    - citation validity: every cited chunk is in the evidence;
    - work-order schema validity and `lockout_required` correctness;
    - abstain correctness on traps;
    - steps, tokens and latency per task.
  - Offline gate added to CI with the scripted LLM. Live results go to `eval/results/agent_<date>.json`.
- **Docs:**
  - README architecture and run instructions;
  - RESULTS section "v2 agent" with the eval and benchmark numbers and caveats;
  - INTERVIEW_PREP update;
  - `docs/MCP.md`.
- **Merge:**
  - a PR `feature/v2` → `main`; CI green;
  - the v1 numbers are re-checked offline;
  - tag `v2.0` after merge.
- **Risks:**
  - an OTel exporter failure must never fail a request: use a batch processor with a timeout and swallow exporter errors;
  - eval quota: checkpoint and resume, run on a separate day.
- **Live calls: ≤ 125** (25 tasks × ≤ 5).

## 6. Quota plan

| Step | Live chat calls | Whisper calls | When |
|---|---|---|---|
| 1 Plan | 0 (one `GET /models`, done) | 0 | done |
| 2 VectorStore | 0 | 0 | any day |
| 3 Tools | 0 | 0 | any day |
| 4 Agent + API | ≤ 40 | 0 | not on a v1-eval day |
| 5 UI | ≤ 15 | 0 | |
| 6 MCP | ≤ 5 (optional) | 0 | |
| 7 Voice | ≤ 10 | ≤ 10 | |
| 8 Agent eval | ≤ 125 | 0 | its own day, with `--resume` |
| **Total** | **≤ 195** | **≤ 10** | |

Every live script prints the call count before starting and stops at `--max-live`. The v1 evaluation runs on `main` (held-out and golden_real) take priority and finish before step 4's live calls.

## 7. Open questions for the owner

1. **Work orders.** Is a local SQLite draft plus human confirmation enough, or should a confirmed order be exported (CSV or JSON download)? There is no integration with a real CMMS in v2.
2. **MCP client.** Which client will be used for the manual MCP check in step 6?
3. **Voice clips.** Can you record about 5 short clips (2–3 English, 2–3 Hinglish) for step 7? No public recordings are used.
4. **Qdrant server.** Is Docker available on this machine? Without it, Qdrant runs in local embedded mode only, and the multi-process limitation is documented.
