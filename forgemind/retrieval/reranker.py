"""Second-stage rerankers.

Hybrid search is fast but scores query and passage independently. A
cross-encoder reads them together and is far more precise, but costs one model
pass per pair, so it runs only on the top fused candidates (FM_RERANK_CANDIDATES,
15 by default), never the corpus.

Both rerankers return scores in [0, 1], but the scales differ a lot between models
(they are not probabilities), so the abstain threshold is calibrated per reranker:
see DEFAULT_MIN_RELEVANCE in forgemind/config.py.
"""
from __future__ import annotations

import logging
import math
from typing import Protocol, Sequence

from forgemind.retrieval.indexes import tokenize

log = logging.getLogger(__name__)


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str, max_length: int = 512):
        from sentence_transformers import CrossEncoder

        # max_length caps tokens per (query, passage) pair: cost is roughly linear in it
        self.model = CrossEncoder(model_name, device="cpu", max_length=max_length)
        self.name = model_name

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        raw = [float(x) for x in self.model.predict([(query, p) for p in passages], batch_size=32,
                                                     show_progress_bar=False)]
        # Most sentence-transformers versions already apply a sigmoid for 1-label
        # models; apply it only if we received raw logits, never twice.
        if all(0.0 <= x <= 1.0 for x in raw):
            return raw
        return [1.0 / (1.0 + math.exp(-x)) for x in raw]


class LexicalReranker:
    """Offline fallback: weighted query-term and bigram coverage of the passage."""

    name = "lexical-coverage"

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        q = tokenize(query)
        if not q:
            return [0.0] * len(passages)
        q_set = set(q)
        q_bi = set(zip(q, q[1:]))
        out = []
        for p in passages:
            toks = tokenize(p)
            t_set = set(toks)
            uni = len(q_set & t_set) / len(q_set)
            bi = (len(q_bi & set(zip(toks, toks[1:]))) / len(q_bi)) if q_bi else uni
            out.append(0.7 * uni + 0.3 * bi)
        return out


def build_reranker(kind: str, model_name: str, max_length: int = 512) -> Reranker | None:
    if kind == "none":
        return None
    if kind in {"auto", "cross-encoder"}:
        try:
            return CrossEncoderReranker(model_name, max_length)
        except Exception as exc:
            if kind == "cross-encoder":
                raise
            log.warning("cross-encoder unavailable (%s); using LexicalReranker", exc)
    return LexicalReranker()
