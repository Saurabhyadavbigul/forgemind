"""Semantic cache.

Two levels:
1. Exact match on normalised text: dict lookup, O(1).
2. Semantic match: cosine similarity against all cached query vectors with one
   matrix-vector product over a preallocated array, O(n*d), no Python loop.

Entries expire after `ttl_s`; when full, the least recently used entry is
evicted. A high threshold (0.92 by default) is used because a wrong cache hit
("pump overheating" served for "motor overheating") is worse than a miss.
Entries carry a `scope` (retrieval mode + defect label): a lookup only matches
entries of the same scope, so a "dense" answer is never served for "hybrid_rerank".
Thread-safe for use behind a multi-threaded API server.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np


def _norm_text(q: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", q.lower())).strip()


@dataclass(slots=True)
class CacheHit:
    value: Any
    similarity: float
    exact: bool


class SemanticCache:
    def __init__(self, dim: int, max_items: int = 2000, threshold: float = 0.92, ttl_s: float = 86400):
        self.dim, self.max_items, self.threshold, self.ttl_s = dim, max_items, threshold, ttl_s
        self._vecs = np.zeros((max_items, dim), dtype=np.float32)
        self._alive = np.zeros(max_items, dtype=bool)
        self._created = np.zeros(max_items, dtype=np.float64)
        self._used = np.zeros(max_items, dtype=np.int64)   # LRU tick (a counter: time.time() is ~15 ms coarse on Windows)
        self._tick = 0
        self._values: list[Any] = [None] * max_items
        self._keys: list[str | None] = [None] * max_items
        self._scopes: list[str | None] = [None] * max_items
        self._exact: dict[str, int] = {}
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def __len__(self) -> int:
        return int(self._alive.sum())

    def _expire(self, now: float) -> None:
        dead = self._alive & (now - self._created > self.ttl_s)
        for slot in np.flatnonzero(dead):
            self._exact.pop(self._keys[slot], None)
        self._alive &= ~dead

    def get(self, query: str, vec: np.ndarray, scope: str = "") -> CacheHit | None:
        now = time.time()
        key = f"{scope}|{_norm_text(query)}"
        with self._lock:
            self._expire(now)
            slot = self._exact.get(key)
            if slot is not None and self._alive[slot]:
                self._used[slot] = self._next_tick()
                self.hits += 1
                return CacheHit(self._values[slot], 1.0, True)
            if self._alive.any():
                sims = self._vecs @ vec
                sims[~self._alive] = -1.0
                sims[[s != scope for s in self._scopes]] = -1.0
                best = int(np.argmax(sims))
                if sims[best] >= self.threshold:
                    self._used[best] = self._next_tick()
                    self.hits += 1
                    return CacheHit(self._values[best], float(sims[best]), False)
            self.misses += 1
            return None

    def put(self, query: str, vec: np.ndarray, value: Any, scope: str = "") -> None:
        now = time.time()
        key = f"{scope}|{_norm_text(query)}"
        with self._lock:
            free = np.flatnonzero(~self._alive)
            if free.size:
                slot = int(free[0])
            else:                                   # evict least recently used
                slot = int(np.argmin(self._used))
                self._exact.pop(self._keys[slot], None)
            self._vecs[slot] = vec
            self._alive[slot] = True
            self._created[slot] = now
            self._used[slot] = self._next_tick()
            self._values[slot] = value
            self._keys[slot] = key
            self._scopes[slot] = scope
            self._exact[key] = slot

    def _next_tick(self) -> int:
        self._tick += 1
        return self._tick

    def clear(self) -> None:
        with self._lock:
            self._alive[:] = False
            self._exact.clear()

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
