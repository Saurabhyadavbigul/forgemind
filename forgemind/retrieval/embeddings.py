"""Embedding models.

- `STEmbedder`: sentence-transformers (default BAAI/bge-small-en-v1.5, 384-d,
  runs on CPU). bge models want an instruction prefix on queries only.
- `HashingEmbedder`: zero-download fallback (word + char n-gram hashing). Used
  in CI and when there is no internet. Lower quality, same interface.

All vectors are L2-normalised float32, so cosine similarity = dot product.
"""
from __future__ import annotations

import logging
from typing import Protocol, Sequence

import numpy as np

log = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.maximum(norms, 1e-12)


class STEmbedder:
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device="cpu")
        self.name = model_name
        get_dim = getattr(self.model, "get_sentence_embedding_dimension", None) or \
            getattr(self.model, "get_embedding_dimension", None)
        dim = get_dim() if get_dim else None
        self.dim = int(dim or self.model.encode(["probe"]).shape[-1])
        self.batch_size = batch_size
        self._is_bge = "bge" in model_name.lower()

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return _normalise(self.model.encode(list(texts), batch_size=self.batch_size, show_progress_bar=False))

    def embed_query(self, text: str) -> np.ndarray:
        q = (self.QUERY_PREFIX + text) if self._is_bge else text
        return _normalise(self.model.encode([q], show_progress_bar=False))[0]


class HashingEmbedder:
    """Deterministic offline embedder: hashed word unigrams/bigrams + char 4-grams."""

    def __init__(self, dim: int = 1024):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.name = f"hashing-{dim}"
        self.dim = dim
        self._word = HashingVectorizer(n_features=dim, ngram_range=(1, 2), alternate_sign=False,
                                       stop_words="english", norm="l2")
        self._char = HashingVectorizer(n_features=dim, analyzer="char_wb", ngram_range=(4, 4),
                                       alternate_sign=False, norm="l2")

    def _vec(self, texts: Sequence[str]) -> np.ndarray:
        m = self._word.transform(texts).toarray() + 0.5 * self._char.transform(texts).toarray()
        return _normalise(m)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._vec(list(texts))

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec([text])[0]


def build_embedder(kind: str, model_name: str) -> Embedder:
    if kind in {"auto", "st"}:
        try:
            return STEmbedder(model_name)
        except Exception as exc:  # no package / no internet
            if kind == "st":
                raise
            log.warning("sentence-transformers unavailable (%s); using offline HashingEmbedder", exc)
    return HashingEmbedder()
