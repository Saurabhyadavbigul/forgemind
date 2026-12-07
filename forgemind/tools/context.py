"""Per-request state shared by the tools: the engine, the work-order store and the evidence seen so far.

Evidence numbering is per request: the first chunk any tool returns is [1], the next new one [2], and a
chunk returned again keeps its number. So an answer that cites [n] after several searches is unambiguous,
and a work-order draft can only cite chunks that a tool really returned in this request.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from forgemind.retrieval.vector_store import chunk_payload
from forgemind.schemas import Chunk, Usage
from forgemind.tools.schemas import Passage

if TYPE_CHECKING:          # pragma: no cover
    from forgemind.agent.pipeline import ForgeMind
    from forgemind.tools.work_orders import WorkOrderStore


class ToolError(Exception):
    """An expected, explainable tool failure; returned to the caller as an error result, not raised."""


@dataclass
class ToolContext:
    fm: "ForgeMind"
    store: "WorkOrderStore | None" = None
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    language: str = "en"                                  # language of the user's original request
    evidence: dict[str, Passage] = field(default_factory=dict)   # chunk_id -> passage, in first-seen order
    chunks: dict[str, Chunk] = field(default_factory=dict)
    llm_usage: list[Usage] = field(default_factory=list)          # LLM calls made inside tools (translation)
    best_confidence: float | None = None                         # best rerank confidence of the searches

    def add_evidence(self, chunk: Chunk, score: float) -> Passage:
        if chunk.chunk_id in self.evidence:
            return self.evidence[chunk.chunk_id]
        p = chunk_payload(chunk, 0)
        passage = Passage(n=len(self.evidence) + 1, chunk_id=chunk.chunk_id, citation=chunk.citation(),
                          text=chunk.text, score=round(float(score), 4), source_type=p["source_type"],
                          equipment_type=p["equipment_type"])
        self.evidence[chunk.chunk_id] = passage
        self.chunks[chunk.chunk_id] = chunk
        return passage
