"""Shared data structures. Plain dataclasses keep the core fast and dependency-light."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Chunk:
    chunk_id: str          # stable id: "<doc_id>::<n>"
    doc_id: str            # path relative to the docs folder, e.g. "pumps/manual.pdf"
    title: str             # human-readable document title
    section: str           # nearest heading path, e.g. "Motors > Overheating"
    page: int              # 1-based page (1 for non-paged sources, row number for CSV logs)
    text: str

    def citation(self) -> str:
        loc = f"row {self.page}" if self.doc_id.lower().endswith(".csv") else f"p.{self.page}"
        return f"{self.title}, {loc}" + (f" - {self.section}" if self.section else "")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Retrieved:
    chunk: Chunk
    score: float                     # final score (rerank score if reranked, else fused)
    dense_rank: int | None = None
    sparse_rank: int | None = None


@dataclass(slots=True)
class Usage:
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


@dataclass(slots=True)
class Answer:
    query: str
    text: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    route: str = ""                    # "cache" | "small" | "large" | "blocked" | "abstain"
    defect: dict[str, Any] | None = None
    usage: Usage = field(default_factory=Usage)
    latency_ms: dict[str, float] = field(default_factory=dict)   # per stage
    cache_hit: bool = False
    rewritten_query: str | None = None
    language: str = "en"               # "en" | "hinglish" | "hi" (detected from the question)
    translated_query: str | None = None   # English text used for retrieval, if translated

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
