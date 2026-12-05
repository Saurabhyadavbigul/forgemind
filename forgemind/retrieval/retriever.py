"""Retrieval pipeline: (multi-)query -> dense + BM25 -> RRF fusion -> rerank -> top-k.

Modes (used by the ablation study):
    dense          vector search only (the "naive RAG" baseline)
    sparse         BM25 only
    hybrid         dense + BM25 fused with Reciprocal Rank Fusion
    hybrid_rerank  hybrid, then cross-encoder rerank   <- production default
"""
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from forgemind.retrieval.embeddings import Embedder
from forgemind.retrieval.indexes import top_k
from forgemind.retrieval.knowledge_base import KnowledgeBase
from forgemind.retrieval.reranker import Reranker
from forgemind.retrieval.vector_store import Filters, NumpyStore, VectorStore, chunk_payload, filter_mask
from forgemind.schemas import Retrieved

MODES = ("dense", "sparse", "hybrid", "hybrid_rerank")


@dataclass(slots=True)
class RetrievalResult:
    items: list[Retrieved]
    confidence: float | None      # top rerank score in [0,1]; None when no reranker ran
    timings: dict[str, float] = field(default_factory=dict)   # "retrieval" (search + fusion), "rerank" (ms)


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
                 candidates: int = 30, final_k: int = 5, rrf_k: int = 60, max_per_section: int = 2,
                 rerank_candidates: int | None = None, store: VectorStore | None = None):
        self.kb, self.embedder, self.reranker = kb, embedder, reranker
        # dense search backend; the default is the v1 in-memory NumPy index
        self.store = store if store is not None else NumpyStore.from_chunks(kb.dense, kb.chunks)
        self._payloads: list[dict] | None = None
        self.candidates, self.final_k, self.rrf_k = candidates, final_k, rrf_k
        # only the top-N fused results go through the (slow) cross-encoder
        self.rerank_candidates = rerank_candidates or candidates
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

    @property
    def payloads(self) -> list[dict]:
        if self._payloads is None:
            self._payloads = [chunk_payload(c, i) for i, c in enumerate(self.kb.chunks)]
        return self._payloads

    def _bm25_search(self, query: str, mask: np.ndarray | None) -> np.ndarray:
        if mask is None:
            return self.kb.bm25.search(query, self.candidates)[0]          # the v1 code path
        s = np.where(mask, self.kb.bm25.scores(query), 0.0)
        idx = top_k(s, self.candidates)
        return idx[s[idx] > 0]

    def retrieve(self, queries: str | Sequence[str], mode: str = "hybrid_rerank",
                 k: int | None = None, rerank_cache: dict[int, float] | None = None,
                 filters: Filters | None = None) -> RetrievalResult:
        """`rerank_cache` (chunk index -> score) lets a second call with the same first
        query skip pairs that were already scored, e.g. after a query rewrite.
        `filters` (doc / source_type / equipment_type / section) restricts both the dense
        and the BM25 search; see forgemind.retrieval.vector_store."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        mask = filter_mask(self.payloads, filters) if filters else None
        if mask is not None and not mask.any():
            return RetrievalResult([], 0.0 if mode == "hybrid_rerank" and self.reranker is not None else None,
                                   {"retrieval": 0.0})
        queries = [queries] if isinstance(queries, str) else [q for q in queries if q]
        k = k or self.final_k
        t0 = time.perf_counter()
        rankings: list[list[int]] = []
        dense_rank: dict[int, int] = {}
        sparse_rank: dict[int, int] = {}

        if mode != "sparse":
            for q in queries:
                idx, _ = self.store.search(self.embedder.embed_query(q), self.candidates,
                                           filters if mask is not None else None)
                ranking = idx.tolist()
                rankings.append(ranking)
                for r, i in enumerate(ranking, 1):
                    dense_rank.setdefault(i, r)
        if mode != "dense":
            for q in queries:
                ranking = self._bm25_search(q, mask).tolist()
                rankings.append(ranking)
                for r, i in enumerate(ranking, 1):
                    sparse_rank.setdefault(i, r)

        fused = rrf_fuse(rankings, self.rrf_k)[: self.candidates]
        timings = {"retrieval": round((time.perf_counter() - t0) * 1000, 2)}

        def make(i: int, s: float) -> Retrieved:
            return Retrieved(self.kb.chunks[i], float(s), dense_rank.get(i), sparse_rank.get(i))

        if mode == "hybrid_rerank" and self.reranker is not None and fused:
            t1 = time.perf_counter()
            ids = [i for i, _ in fused[: self.rerank_candidates]]
            cache = rerank_cache if rerank_cache is not None else {}
            todo = [i for i in ids if i not in cache]
            if todo:
                cache.update(zip(todo, self.reranker.score(queries[0], [self.kb.chunks[i].text for i in todo])))
            ranked = self._diverse(sorted(((i, cache[i]) for i in ids), key=lambda x: x[1], reverse=True), k)
            timings["rerank"] = round((time.perf_counter() - t1) * 1000, 2)
            return RetrievalResult([make(i, s) for i, s in ranked], ranked[0][1] if ranked else 0.0, timings)

        return RetrievalResult([make(i, s) for i, s in self._diverse(fused, k)], None, timings)
