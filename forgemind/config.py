"""Central configuration.

All settings come from environment variables (or a local `.env` file) so the
same code runs on a laptop, in Docker and in CI without edits.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger(__name__)

# The defaults below are the setup evaluated in docs/RESULTS.md, so a fresh deploy
# (Docker / Hugging Face, no .env) runs the system that was measured.
REAL_DOCS_DIR = "data/raw"
SAMPLE_DOCS_DIR = "data/sample_docs"
DOC_SUFFIXES = {".pdf", ".md", ".markdown", ".txt", ".csv"}
# Abstain threshold per reranker: scores are not comparable across rerankers.
# MiniLM and bge values were calibrated on eval/golden_real.jsonl (docs/RESULTS.md);
# the lexical value is for the offline fallback used in tests and CI.
DEFAULT_MIN_RELEVANCE = {
    "cross-encoder/ms-marco-MiniLM-L-6-v2": 0.0025,
    "BAAI/bge-reranker-base": 0.0251,
    "lexical-coverage": 0.15,
}


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (avoids an extra dependency). Existing env vars win."""
    if not path.exists() or _env_bool("FM_SKIP_DOTENV", False):
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():   # utf-8-sig: BOM safe
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if value[:1] in {'"', "'"}:
            value = value[1:].split(value[0], 1)[0]          # quoted: keep everything inside quotes
        else:
            value = value.split(" #", 1)[0].strip()          # unquoted: drop inline comment
        if value:
            os.environ.setdefault(key.strip(), value)


def _env(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _env_float(key: str, default: float) -> float:
    return float(os.environ.get(key, default))


def _env_int(key: str, default: int) -> int:
    return int(os.environ.get(key, default))


def _env_bool(key: str, default: bool) -> bool:
    return os.environ.get(key, str(default)).lower() in {"1", "true", "yes", "on"}


def _has_docs(folder: Path) -> bool:
    return folder.is_dir() and any(p.is_file() and p.suffix.lower() in DOC_SUFFIXES for p in folder.rglob("*"))


def _default_docs_dir() -> Path:
    """FM_DOCS_DIR if set; else data/raw (the real manuals), falling back to the sample docs."""
    if os.environ.get("FM_DOCS_DIR"):
        return ROOT / os.environ["FM_DOCS_DIR"]
    if _has_docs(ROOT / REAL_DOCS_DIR):
        return ROOT / REAL_DOCS_DIR
    log.warning("%s has no documents; using the demo documents in %s. "
                "Run: python scripts/download_manuals.py", REAL_DOCS_DIR, SAMPLE_DOCS_DIR)
    return ROOT / SAMPLE_DOCS_DIR


def _env_optional_float(key: str) -> float | None:
    value = os.environ.get(key, "").strip()
    return float(value) if value else None


@dataclass(frozen=True)
class Settings:
    # Paths
    docs_dir: Path = field(default_factory=_default_docs_dir)
    index_dir: Path = field(default_factory=lambda: ROOT / _env("FM_INDEX_DIR", "data/index"))
    metrics_db: Path = field(default_factory=lambda: ROOT / _env("FM_METRICS_DB", "data/metrics.sqlite"))
    # v2 tools: work-order drafts (SQLite) and the maintenance-log CSV (default: found in docs_dir)
    work_orders_db: Path = field(default_factory=lambda: ROOT / _env("FM_WORK_ORDERS_DB", "data/work_orders.sqlite"))
    logs_path: Path | None = field(
        default_factory=lambda: (ROOT / _env("FM_LOGS_PATH", "")) if _env("FM_LOGS_PATH", "") else None)
    # v2 agent: session checkpoints (SQLite; in memory on a public demo) and per-session limits
    agent_db: Path = field(default_factory=lambda: ROOT / _env("FM_AGENT_DB", "data/agent_sessions.sqlite"))
    agent_model: str = field(default_factory=lambda: _env("FM_AGENT_MODEL", ""))     # "" = small_model
    agent_max_llm_calls: int = field(default_factory=lambda: _env_int("FM_AGENT_MAX_LLM_CALLS", 5))
    agent_max_tool_calls: int = field(default_factory=lambda: _env_int("FM_AGENT_MAX_TOOL_CALLS", 4))
    agent_max_searches: int = field(default_factory=lambda: _env_int("FM_AGENT_MAX_SEARCHES", 2))
    agent_max_clarifications: int = field(default_factory=lambda: _env_int("FM_AGENT_MAX_CLARIFICATIONS", 2))
    agent_max_tokens: int = field(default_factory=lambda: _env_int("FM_AGENT_MAX_TOKENS", 20000))
    # scripted demo planner instead of the real LLM (UI checks / screenshots; never calls an API)
    agent_fake_llm: bool = field(default_factory=lambda: _env_bool("FM_AGENT_FAKE_LLM", False))

    # Chunking
    chunk_size: int = field(default_factory=lambda: _env_int("FM_CHUNK_SIZE", 220))  # words
    chunk_overlap: int = field(default_factory=lambda: _env_int("FM_CHUNK_OVERLAP", 40))

    # Embeddings / reranker ("auto" = use sentence-transformers if installed, else offline fallback)
    embedder: str = field(default_factory=lambda: _env("FM_EMBEDDER", "auto"))
    embed_model: str = field(default_factory=lambda: _env("FM_EMBED_MODEL", "BAAI/bge-small-en-v1.5"))
    reranker: str = field(default_factory=lambda: _env("FM_RERANKER", "auto"))
    rerank_model: str = field(default_factory=lambda: _env("FM_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
    # cross-encoder cost grows with pairs x tokens, so only the best fused results are reranked
    rerank_candidates: int = field(default_factory=lambda: _env_int("FM_RERANK_CANDIDATES", 15))
    rerank_max_length: int = field(default_factory=lambda: _env_int("FM_RERANK_MAX_LENGTH", 256))

    # Retrieval
    top_k_candidates: int = field(default_factory=lambda: _env_int("FM_TOP_K_CANDIDATES", 30))
    top_k_final: int = field(default_factory=lambda: _env_int("FM_TOP_K_FINAL", 5))
    rrf_k: int = field(default_factory=lambda: _env_int("FM_RRF_K", 60))
    # Dense vector backend: "numpy" (default, v1 in-memory index) or "qdrant".
    # Qdrant runs embedded in FM_QDRANT_PATH (one process only) unless FM_QDRANT_URL points to a server.
    vector_backend: str = field(default_factory=lambda: _env("FM_VECTOR_BACKEND", "numpy").lower())
    qdrant_url: str = field(default_factory=lambda: _env("FM_QDRANT_URL", "").strip())
    qdrant_path: Path | None = field(
        default_factory=lambda: (ROOT / _env("FM_QDRANT_PATH", "")) if _env("FM_QDRANT_PATH", "") else None)
    qdrant_exact: bool = field(default_factory=lambda: _env_bool("FM_QDRANT_EXACT", True))
    query_rewrite: bool = field(default_factory=lambda: _env_bool("FM_QUERY_REWRITE", True))
    # adaptive rewrite: only call the rewrite LLM when the first retrieval is not confident
    rewrite_below: float = field(default_factory=lambda: _env_float("FM_REWRITE_BELOW", 0.5))
    # Hinglish / Hindi questions are translated to English once (small model) before retrieval
    translate_queries: bool = field(default_factory=lambda: _env_bool("FM_TRANSLATE", True))
    # optional JSON file for translations (the evaluation uses one so reruns cost no LLM calls)
    translation_cache: Path | None = field(
        default_factory=lambda: (Path(_env("FM_TRANSLATION_CACHE", "")) if _env("FM_TRANSLATION_CACHE", "") else None))

    # LLM: "auto" = groq when GROQ_API_KEY is set, else the offline extractive stand-in
    llm_provider: str = field(default_factory=lambda: _env("FM_LLM_PROVIDER", "auto"))
    small_model: str = field(default_factory=lambda: _env("FM_SMALL_MODEL", "openai/gpt-oss-20b"))
    large_model: str = field(default_factory=lambda: _env("FM_LARGE_MODEL", "openai/gpt-oss-120b"))
    llm_timeout_s: float = field(default_factory=lambda: _env_float("FM_LLM_TIMEOUT_S", 30.0))
    max_answer_tokens: int = field(default_factory=lambda: _env_int("FM_MAX_ANSWER_TOKENS", 600))

    # Answer cache
    cache_enabled: bool = field(default_factory=lambda: _env_bool("FM_CACHE_ENABLED", True))
    # exact match (normalised text + mode + defect) is always on; similarity matching is opt-in
    # because near-identical wording can need the opposite answer ("energized" / "de-energized")
    semantic_cache: bool = field(default_factory=lambda: _env_bool("FM_SEMANTIC_CACHE", False))
    cache_threshold: float = field(default_factory=lambda: _env_float("FM_CACHE_THRESHOLD", 0.92))
    cache_max_items: int = field(default_factory=lambda: _env_int("FM_CACHE_MAX_ITEMS", 2000))
    cache_ttl_s: int = field(default_factory=lambda: _env_int("FM_CACHE_TTL_S", 24 * 3600))

    # Guardrails: abstain below this rerank score. None = the calibrated default for the
    # active reranker (DEFAULT_MIN_RELEVANCE); set FM_MIN_RELEVANCE to override.
    min_relevance: float | None = field(default_factory=lambda: _env_optional_float("FM_MIN_RELEVANCE"))

    # Public demo: hides query text, fixes the production mode, and caps usage
    public_demo: bool = field(default_factory=lambda: _env_bool("FM_PUBLIC_DEMO", False))
    demo_max_requests_per_day: int = field(default_factory=lambda: _env_int("FM_DEMO_MAX_REQUESTS_PER_DAY", 150))
    demo_max_questions_per_session: int = field(
        default_factory=lambda: _env_int("FM_DEMO_MAX_QUESTIONS_PER_SESSION", 20))

    # Defect model (TorchScript or ONNX file exported from the Kaggle segmentation notebook)
    defect_model_path: Path = field(
        default_factory=lambda: ROOT / _env("FM_DEFECT_MODEL", "models/defect_model.onnx")
    )


    def qdrant_folder(self) -> Path:
        """Local-mode Qdrant folder: FM_QDRANT_PATH, else <index_dir>/qdrant (next to dense.npy)."""
        return self.qdrant_path or self.index_dir / "qdrant"

    def min_relevance_for(self, reranker_name: str | None) -> float:
        if self.min_relevance is not None:
            return self.min_relevance
        return DEFAULT_MIN_RELEVANCE.get(reranker_name or "", DEFAULT_MIN_RELEVANCE["cross-encoder/ms-marco-MiniLM-L-6-v2"])


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    _load_dotenv(ROOT / ".env")
    return Settings()
