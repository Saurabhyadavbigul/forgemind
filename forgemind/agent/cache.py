"""Answer cache.

Exact level (always on): normalised question text + scope (retrieval mode + defect
label), a dict lookup, O(1).

Semantic level (opt-in, FM_SEMANTIC_CACHE=true): cosine similarity against cached
query vectors with one matrix-vector product, O(n*d). Embeddings place questions
with opposite meanings very close together ("open the terminal box while it is
energized" vs "... after it is de-energized" scored 0.943 with bge-small), and in a
maintenance copilot serving the wrong one is dangerous. So a similarity hit must
also pass `safe_to_reuse`:
  - the same numbers,
  - no difference in negation / contrast words (not, before/after, open/closed,
    min/max, de-/un-/non- prefixes, ...),
  - content-word Jaccard >= 0.8.
These rules are tested on contrast pairs in tests/test_cache_contrast.py.

Entries expire after `ttl_s`; when full, the least recently used entry is evicted.
Thread-safe for use behind a multi-threaded API server.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from forgemind.retrieval.indexes import _STOP

_WORD = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
# words whose presence or absence flips the meaning of a maintenance question
CONTRAST_WORDS = frozenset(
    "not no never none without cannot cant dont doesnt isnt shouldnt wont "
    "before after open opened opening closed close closing on off "
    "min minimum max maximum high higher low lower increase increasing decrease decreasing "
    "energized energised deenergized deenergised start starting stop stopping "
    "inlet outlet suction discharge upstream downstream above below over under "
    "hot cold wet dry full empty loaded unloaded first last safe unsafe allowed forbidden".split()
)
NEGATION_PREFIXES = ("de", "un", "non", "dis", "in", "im")
MIN_JACCARD = 0.8


def _norm_text(q: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", q.lower())).strip()


def _words(q: str) -> list[str]:
    # keep hyphens so "de-energized" stays one token, then drop them for comparison
    return [w.replace("-", "") for w in _WORD.findall(q.lower().replace("’", "'").replace("n't", " not"))]


def _stem(w: str) -> str:
    """Tiny suffix stripper so "leak" / "leaking" / "leaks" count as one content word."""
    for suffix in ("ing", "ed", "es", "s"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            return w[: -len(suffix)]
    return w


def _content(words: list[str]) -> set[str]:
    return {_stem(w) for w in words if w not in _STOP and not w.isdigit()}


def _negated_pair(a: set[str], b: set[str]) -> bool:
    """True if one side has a word the other side has with a negation prefix (energized / deenergized)."""
    for x, y in ((a, b), (b, a)):
        for w in x - y:
            for p in NEGATION_PREFIXES:
                if w.startswith(p) and len(w) - len(p) >= 3 and w[len(p):] in y:
                    return True
    return False


def safe_to_reuse(new_query: str, cached_query: str) -> bool:
    """Rules a similarity hit must pass before a cached answer is served for a different wording."""
    wa, wb = _words(new_query), _words(cached_query)
    if set(_NUMBER.findall(new_query)) != set(_NUMBER.findall(cached_query)):
        return False
    sa, sb = set(wa), set(wb)
    if (sa & CONTRAST_WORDS) != (sb & CONTRAST_WORDS) or _negated_pair(sa, sb):
        return False
    ca, cb = _content(wa), _content(wb)
    if not ca or not cb:
        return False
    return len(ca & cb) / len(ca | cb) >= MIN_JACCARD


@dataclass(slots=True)
class CacheHit:
    value: Any
    similarity: float
    exact: bool


class SemanticCache:
    def __init__(self, dim: int, max_items: int = 2000, threshold: float = 0.92, ttl_s: float = 86400,
                 semantic: bool = False):
        self.dim, self.max_items, self.threshold, self.ttl_s = dim, max_items, threshold, ttl_s
        self.semantic = semantic
        self._vecs = np.zeros((max_items, dim), dtype=np.float32)
        self._alive = np.zeros(max_items, dtype=bool)
        self._created = np.zeros(max_items, dtype=np.float64)
        self._used = np.zeros(max_items, dtype=np.int64)   # LRU tick (a counter: time.time() is ~15 ms coarse on Windows)
        self._tick = 0
        self._values: list[Any] = [None] * max_items
        self._keys: list[str | None] = [None] * max_items
        self._queries: list[str] = [""] * max_items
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
            self._values[slot] = None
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
            if self.semantic and self._alive.any():
                sims = self._vecs @ vec
                sims[~self._alive] = -1.0
                sims[[s != scope for s in self._scopes]] = -1.0
                # best candidates first; the first one that passes the safety rules wins
                for i in np.argsort(-sims)[:5]:
                    if sims[i] < self.threshold:
                        break
                    if safe_to_reuse(query, self._queries[i]):
                        self._used[i] = self._next_tick()
                        self.hits += 1
                        return CacheHit(self._values[i], float(sims[i]), False)
            self.misses += 1
            return None

    def put(self, query: str, vec: np.ndarray, value: Any, scope: str = "") -> None:
        now = time.time()
        key = f"{scope}|{_norm_text(query)}"
        with self._lock:
            slot = self._exact.get(key)                 # same key (e.g. two concurrent misses): overwrite
            if slot is None or not self._alive[slot]:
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
            self._queries[slot] = query
            self._scopes[slot] = scope
            self._exact[key] = slot

    def _next_tick(self) -> int:
        self._tick += 1
        return self._tick

    def clear(self) -> None:
        with self._lock:
            self._alive[:] = False
            self._exact.clear()
            self._values = [None] * self.max_items

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
