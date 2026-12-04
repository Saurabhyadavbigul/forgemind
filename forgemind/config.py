"""Central configuration.

All settings come from environment variables (or a local `.env` file) so the
same code runs on a laptop, in Docker and in CI without edits.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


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


@dataclass(frozen=True)
class Settings:
    # Paths
    docs_dir: Path = field(default_factory=lambda: ROOT / _env("FM_DOCS_DIR", "data/sample_docs"))
    index_dir: Path = field(default_factory=lambda: ROOT / _env("FM_INDEX_DIR", "data/index"))
    metrics_db: Path = field(default_factory=lambda: ROOT / _env("FM_METRICS_DB", "data/metrics.sqlite"))

    # Chunking
    chunk_size: int = field(default_factory=lambda: _env_int("FM_CHUNK_SIZE", 220))  # words
    chunk_overlap: int = field(default_factory=lambda: _env_int("FM_CHUNK_OVERLAP", 40))

    # Embeddings / reranker ("auto" = use sentence-transformers if installed, else offline fallback)
    embedder: str = field(default_factory=lambda: _env("FM_EMBEDDER", "auto"))
    embed_model: str = field(default_factory=lambda: _env("FM_EMBED_MODEL", "BAAI/bge-small-en-v1.5"))
    reranker: str = field(default_factory=lambda: _env("FM_RERANKER", "auto"))
    rerank_model: str = field(default_factory=lambda: _env("FM_RERANK_MODEL", "BAAI/bge-reranker-base"))
    # cross-encoder cost grows with pairs x tokens, so only the best fused results are reranked
    rerank_candidates: int = field(default_factory=lambda: _env_int("FM_RERANK_CANDIDATES", 15))
    rerank_max_length: int = field(default_factory=lambda: _env_int("FM_RERANK_MAX_LENGTH", 256))

    # Retrieval
    top_k_candidates: int = field(default_factory=lambda: _env_int("FM_TOP_K_CANDIDATES", 30))
    top_k_final: int = field(default_factory=lambda: _env_int("FM_TOP_K_FINAL", 5))
    rrf_k: int = field(default_factory=lambda: _env_int("FM_RRF_K", 60))
    query_rewrite: bool = field(default_factory=lambda: _env_bool("FM_QUERY_REWRITE", True))
    # adaptive rewrite: only call the rewrite LLM when the first retrieval is not confident
    rewrite_below: float = field(default_factory=lambda: _env_float("FM_REWRITE_BELOW", 0.5))

    # LLM ("offline" needs no key and is used for tests / demos without internet)
    llm_provider: str = field(default_factory=lambda: _env("FM_LLM_PROVIDER", "offline"))
    small_model: str = field(default_factory=lambda: _env("FM_SMALL_MODEL", "openai/gpt-oss-20b"))
    large_model: str = field(default_factory=lambda: _env("FM_LARGE_MODEL", "openai/gpt-oss-120b"))
    llm_timeout_s: float = field(default_factory=lambda: _env_float("FM_LLM_TIMEOUT_S", 30.0))
    max_answer_tokens: int = field(default_factory=lambda: _env_int("FM_MAX_ANSWER_TOKENS", 600))

    # Semantic cache
    cache_enabled: bool = field(default_factory=lambda: _env_bool("FM_CACHE_ENABLED", True))
    cache_threshold: float = field(default_factory=lambda: _env_float("FM_CACHE_THRESHOLD", 0.92))
    cache_max_items: int = field(default_factory=lambda: _env_int("FM_CACHE_MAX_ITEMS", 2000))
    cache_ttl_s: int = field(default_factory=lambda: _env_int("FM_CACHE_TTL_S", 24 * 3600))

    # Guardrails
    min_relevance: float = field(default_factory=lambda: _env_float("FM_MIN_RELEVANCE", 0.15))

    # Defect model (TorchScript or ONNX file exported from the Kaggle segmentation notebook)
    defect_model_path: Path = field(
        default_factory=lambda: ROOT / _env("FM_DEFECT_MODEL", "models/defect_model.onnx")
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    _load_dotenv(ROOT / ".env")
    return Settings()
