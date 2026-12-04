"""Dense and sparse indexes, both stored as plain files.

DenseIndex
    Row-normalised float32 matrix. Search = one matrix-vector product, O(N*d),
    then `argpartition` for top-k in O(N) instead of a full O(N log N) sort.
    For a plant-manuals corpus (10^3 to 10^5 chunks) this is a few ms on CPU,
    faster than a network hop to a vector DB. For millions of chunks, swap in
    Qdrant/FAISS behind the same `search` signature.

BM25Index
    Okapi BM25 precomputed into a sparse CSR matrix (terms x docs). A query
    only touches the posting lists of its own terms, so cost is
    O(sum of posting lengths), not O(N).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from scipy import sparse

_TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
_STOP = frozenset(
    "a an and are as at be by for from has have how i if in into is it its of on or should "
    "that the their then there these this to was what when where which while who why will with "
    "do does did can could my our we you your me".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest scores, sorted descending. O(N + k log k)."""
    k = min(k, scores.shape[0])
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx], kind="stable")]


class DenseIndex:
    def __init__(self, vectors: np.ndarray):
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)

    def search(self, query_vec: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        scores = self.vectors @ query_vec.astype(np.float32)
        idx = top_k(scores, k)
        return idx, scores[idx]

    def save(self, path: Path) -> None:
        np.save(path, self.vectors)

    @classmethod
    def load(cls, path: Path) -> "DenseIndex":
        return cls(np.load(path))      # no mmap: a memory-mapped file stays locked on Windows


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.vocab: dict[str, int] = {}
        self.matrix: sparse.csr_matrix | None = None   # (n_terms, n_docs) BM25 weights

    def fit(self, texts: list[str]) -> "BM25Index":
        rows, cols, tfs = [], [], []
        lengths = np.zeros(len(texts), dtype=np.float32)
        for d, text in enumerate(texts):
            toks = tokenize(text)
            lengths[d] = len(toks)
            counts: dict[int, int] = {}
            for t in toks:
                tid = self.vocab.setdefault(t, len(self.vocab))
                counts[tid] = counts.get(tid, 0) + 1
            rows.extend(counts.keys())
            cols.extend([d] * len(counts))
            tfs.extend(counts.values())

        n_docs = len(texts)
        tf = np.asarray(tfs, dtype=np.float32)
        rows_a = np.asarray(rows, dtype=np.int64)
        cols_a = np.asarray(cols, dtype=np.int64)
        df = np.bincount(rows_a, minlength=len(self.vocab)).astype(np.float32)
        idf = np.log1p((n_docs - df + 0.5) / (df + 0.5))
        avgdl = float(lengths.mean()) if n_docs else 1.0
        denom = tf + self.k1 * (1 - self.b + self.b * lengths[cols_a] / max(avgdl, 1e-9))
        weights = idf[rows_a] * tf * (self.k1 + 1) / denom
        self.matrix = sparse.csr_matrix((weights, (rows_a, cols_a)), shape=(len(self.vocab), n_docs))
        return self

    def scores(self, query: str) -> np.ndarray:
        assert self.matrix is not None, "index not fitted"
        ids = [self.vocab[t] for t in set(tokenize(query)) if t in self.vocab]
        if not ids:
            return np.zeros(self.matrix.shape[1], dtype=np.float32)
        return np.asarray(self.matrix[ids].sum(axis=0)).ravel()

    def search(self, query: str, k: int) -> tuple[np.ndarray, np.ndarray]:
        s = self.scores(query)
        idx = top_k(s, k)
        keep = s[idx] > 0
        return idx[keep], s[idx][keep]

    def save(self, folder: Path) -> None:
        sparse.save_npz(folder / "bm25.npz", self.matrix)
        (folder / "bm25_vocab.json").write_text(json.dumps(self.vocab))

    @classmethod
    def load(cls, folder: Path) -> "BM25Index":
        obj = cls()
        obj.matrix = sparse.load_npz(folder / "bm25.npz").tocsr()
        obj.vocab = json.loads((folder / "bm25_vocab.json").read_text())
        return obj
