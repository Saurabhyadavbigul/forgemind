"""Retrieval pipeline: (multi-)query -> dense + BM25 -> RRF fusion -> rerank -> top-k.

Modes (used by the ablation study):
    dense          vector search only (the "naive RAG" baseline)
    sparse         BM25 only
    hybrid         dense + BM25 fused with Reciprocal Rank Fusion
    hybrid_rerank  hybrid, then cross-encoder rerank   <- production default
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

from forgemind.retrieval.embeddings import Embedder
from forgemind.retrieval.knowledge_base import KnowledgeBase
from forgemind.retrieval.reranker import Reranker
from forgemind.schemas import Retrieved

MODES = ("dense", "sparse", "hybrid", "hybrid_rerank")


@dataclass(slots=True)
class RetrievalResult:
    items: list[Retrieved]
    confidence: float | None      # top rerank score in [0,1]; None when no reranker ran


def rrf_fuse(rankings: Sequence[Sequence[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score(d) = sum_r 1 / (k + rank_r(d)).

    Uses only ranks, so it needs no score calibration between BM25 (unbounded)
    and cosine similarity ([-1, 1]). O(total list length).
    """
    fused: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] += 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


class Retriever:
    def __init__(self, kb: KnowledgeBase, embedder: Embedder, reranker: Reranker | None,
                 candidates: int = 30, final_k: int = 5, rrf_k: int = 60, max_per_section: int = 2):
        self.kb, self.embedder, self.reranker = kb, embedder, reranker
        self.candidates, self.final_k, self.rrf_k = candidates, final_k, rrf_k
        self.max_per_section = max_per_section

    def _diverse(self, ranked: list[tuple[int, float]], k: int) -> list[tuple[int, float]]:
        """Keep at most `max_per_section` chunks per (document, section).

        Stops near-duplicate chunks (e.g. 50 similar log rows) from filling the
        whole context window, so the LLM sees several distinct sources. O(n).
        """
        counts: dict[tuple[str, str], int] = defaultdict(int)
        out = []
        for i, s in ranked:
            c = self.kb.chunks[i]
            key = (c.doc_id, c.section)
            if counts[key] < self.max_per_section:
                counts[key] += 1
                out.append((i, s))
                if len(out) == k:
                    break
        return out

    def retrieve(self, queries: str | Sequence[str], mode: str = "hybrid_rerank",
                 k: int | None = None) -> RetrievalResult:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        queries = [queries] if isinstance(queries, str) else [q for q in queries if q]
        k = k or self.final_k
        rankings: list[list[int]] = []
        dense_rank: dict[int, int] = {}
        sparse_rank: dict[int, int] = {}

        if mode != "sparse":
            for q in queries:
                idx, _ = self.kb.dense.search(self.embedder.embed_query(q), self.candidates)
                ranking = idx.tolist()
                rankings.append(ranking)
                for r, i in enumerate(ranking, 1):
                    dense_rank.setdefault(i, r)
        if mode != "dense":
            for q in queries:
                idx, _ = self.kb.bm25.search(q, self.candidates)
                ranking = idx.tolist()
                rankings.append(ranking)
                for r, i in enumerate(ranking, 1):
                    sparse_rank.setdefault(i, r)

        fused = rrf_fuse(rankings, self.rrf_k)[: self.candidates]

        def make(i: int, s: float) -> Retrieved:
            return Retrieved(self.kb.chunks[i], float(s), dense_rank.get(i), sparse_rank.get(i))

        if mode == "hybrid_rerank" and self.reranker is not None and fused:
            ids = [i for i, _ in fused]
            scores = self.reranker.score(queries[0], [self.kb.chunks[i].text for i in ids])
            ranked = self._diverse(sorted(zip(ids, scores), key=lambda x: x[1], reverse=True), k)
            return RetrievalResult([make(i, s) for i, s in ranked], ranked[0][1] if ranked else 0.0)

        return RetrievalResult([make(i, s) for i, s in self._diverse(fused, k)], None)
