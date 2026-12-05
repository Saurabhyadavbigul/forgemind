"""Pluggable dense vector store: NumPy (default, the v1 DenseIndex) or Qdrant.

Both backends implement the same contract as `DenseIndex.search`:
    search(query_vec, k, filters=None) -> (chunk indices int64, scores float32), best first

Row i of the vector matrix is always chunk i of the KnowledgeBase, so the Qdrant point id
is the chunk index and the rest of the pipeline (RRF, rerank, citations) is unchanged.

Metadata filters (used by the v2 tools), each value a string or a list of strings (match any):
    doc             document id, e.g. "doe_pumps.pdf"
    source_type     manual | sop | log
    equipment_type  motor | pump | compressed_air | safety | defect | other
    section         exact section heading

Qdrant modes
    local   QdrantClient(path=data/index/qdrant): embedded, no server, exact brute force.
            Only ONE process can open the folder (file lock).
    server  FM_QDRANT_URL=http://localhost:6333 (docker compose --profile qdrant up -d qdrant):
            many processes; HNSW search, or exact search when FM_QDRANT_EXACT=true (default).
"""
from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Protocol, Sequence

import numpy as np

from forgemind.retrieval.indexes import DenseIndex, top_k
from forgemind.schemas import Chunk

log = logging.getLogger(__name__)

BACKENDS = ("numpy", "qdrant")
FILTER_KEYS = ("doc", "source_type", "equipment_type", "section")
SOURCE_TYPES = ("manual", "sop", "log")
EQUIPMENT_TYPES = ("motor", "pump", "compressed_air", "safety", "defect", "other")
COLLECTION_PREFIX = "forgemind_chunks"

Filters = Mapping[str, "str | Sequence[str]"]

# first match wins: "compressed air" before "motor" (the compressed-air sourcebook talks about
# compressor motors), "pump" before "motor" (pump manuals mention drive motors)
_EQUIPMENT_RULES: list[tuple[str, re.Pattern]] = [
    ("compressed_air", re.compile(r"compressed[ _-]?air|compressor")),
    ("defect", re.compile(r"defect")),
    ("safety", re.compile(r"lockout|tagout|loto|osha|safety|hazardous energy")),
    ("pump", re.compile(r"pump")),
    ("motor", re.compile(r"motor|drive")),
]


class VectorStoreError(RuntimeError):
    """Raised with a message the user can act on (e.g. the Qdrant local-mode file lock)."""


# --------------------------------------------------------------------------- payload
def source_type(chunk: Chunk) -> str:
    doc = chunk.doc_id.lower()
    if doc.endswith(".csv"):
        return "log"
    stem_words = re.split(r"[^a-z0-9]+", Path(doc).stem)
    return "sop" if "sop" in stem_words or "sop" in chunk.title.lower().split() else "manual"


def equipment_type(chunk: Chunk) -> str:
    """Derived from the document (manuals, SOPs) or, for log rows, the equipment column (= section)."""
    text = (chunk.section if chunk.doc_id.lower().endswith(".csv") else f"{chunk.doc_id} {chunk.title}").lower()
    for label, pattern in _EQUIPMENT_RULES:
        if pattern.search(text):
            return label
    return "other"


def chunk_payload(chunk: Chunk, idx: int) -> dict:
    return {"idx": idx, "chunk_id": chunk.chunk_id, "doc": chunk.doc_id, "section": chunk.section,
            "page": chunk.page, "source_type": source_type(chunk), "equipment_type": equipment_type(chunk)}


def normalise_filters(filters: Filters | None) -> dict[str, tuple[str, ...]]:
    """{key: tuple of allowed values}; empty dict = no filter. Unknown keys are an error, not ignored."""
    out: dict[str, tuple[str, ...]] = {}
    for key, value in (filters or {}).items():
        if key not in FILTER_KEYS:
            raise ValueError(f"unknown filter '{key}'; allowed: {FILTER_KEYS}")
        if value is None:
            continue
        values = (value,) if isinstance(value, str) else tuple(value)
        if not values:
            continue
        out[key] = tuple(sorted(set(map(str, values))))
    return out


def filter_mask(payloads: Sequence[dict], filters: Filters | None) -> np.ndarray | None:
    """Boolean mask over chunks (None = everything allowed)."""
    f = normalise_filters(filters)
    if not f:
        return None
    return np.fromiter((all(p[k] in vals for k, vals in f.items()) for p in payloads), dtype=bool,
                       count=len(payloads))


# --------------------------------------------------------------------------- protocol
class VectorStore(Protocol):
    name: str

    def __len__(self) -> int: ...

    def search(self, query_vec: np.ndarray, k: int, filters: Filters | None = None
               ) -> tuple[np.ndarray, np.ndarray]: ...

    def close(self) -> None: ...


# --------------------------------------------------------------------------- numpy
class NumpyStore:
    """The v1 DenseIndex (exact dot product over normalised vectors) plus metadata filters."""
    name = "numpy"

    def __init__(self, dense: DenseIndex, payloads: Sequence[dict] | None = None):
        self.dense = dense
        self.payloads = list(payloads) if payloads is not None else None
        self._masks: dict[tuple, np.ndarray | None] = {}

    @classmethod
    def from_chunks(cls, dense: DenseIndex, chunks: Sequence[Chunk]) -> "NumpyStore":
        return cls(dense, [chunk_payload(c, i) for i, c in enumerate(chunks)])

    def __len__(self) -> int:
        return int(self.dense.vectors.shape[0])

    def _mask(self, filters: Filters | None) -> np.ndarray | None:
        key = tuple(sorted(normalise_filters(filters).items()))
        if not key:
            return None
        if self.payloads is None:
            raise ValueError("this NumpyStore has no payloads; build it with NumpyStore.from_chunks to filter")
        if key not in self._masks:
            self._masks[key] = filter_mask(self.payloads, filters)
        return self._masks[key]

    def search(self, query_vec: np.ndarray, k: int, filters: Filters | None = None
               ) -> tuple[np.ndarray, np.ndarray]:
        mask = self._mask(filters)
        if mask is None:
            return self.dense.search(query_vec, k)         # exactly the v1 code path
        allowed = np.flatnonzero(mask)
        if allowed.size == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        scores = self.dense.vectors[allowed] @ query_vec.astype(np.float32)
        local = top_k(scores, k)
        return allowed[local].astype(np.int64), scores[local]

    def close(self) -> None:
        pass


# --------------------------------------------------------------------------- qdrant
def fingerprint(vectors: np.ndarray, chunks: Sequence[Chunk], embedder: str) -> str:
    """Changes whenever the vectors, the chunk ids or the embedder change -> collection is rebuilt."""
    h = hashlib.sha256(embedder.encode())
    h.update(str(vectors.shape).encode())
    h.update(np.ascontiguousarray(vectors, dtype=np.float32).tobytes())
    for c in chunks:
        h.update(c.chunk_id.encode())
    return h.hexdigest()[:12]


@dataclass(frozen=True)
class QdrantConfig:
    url: str | None = None           # server mode when set
    path: Path | None = None         # local mode folder (ignored in server mode)
    exact: bool = True               # exact search on the server (local mode is always exact)
    api_key: str | None = None
    in_memory: bool = False          # QdrantClient(":memory:"), for tests and benchmarks


LOCK_HELP = ("The Qdrant local folder {path} is already open in another process (Qdrant local mode allows "
             "only one process, e.g. the API OR the Streamlit UI). To run the API and the UI together, start "
             "the Qdrant server and point both at it:\n"
             "    docker compose --profile qdrant up -d qdrant\n"
             "    set FM_QDRANT_URL=http://localhost:6333\n"
             "or use the default backend: FM_VECTOR_BACKEND=numpy.")


def _connect(cfg: QdrantConfig):
    try:
        from qdrant_client import QdrantClient
    except ImportError as exc:      # pragma: no cover - dependency is in requirements
        raise VectorStoreError("FM_VECTOR_BACKEND=qdrant needs qdrant-client: pip install qdrant-client") from exc
    if cfg.in_memory:
        return QdrantClient(location=":memory:")
    if cfg.url:
        return QdrantClient(url=cfg.url, api_key=cfg.api_key, timeout=30)
    if cfg.path is None:
        raise VectorStoreError("Qdrant local mode needs a folder (FM_QDRANT_PATH) or a server (FM_QDRANT_URL)")
    cfg.path.mkdir(parents=True, exist_ok=True)
    try:
        return QdrantClient(path=str(cfg.path))
    except RuntimeError as exc:
        if "already accessed" in str(exc) or "lock" in str(exc).lower():
            raise VectorStoreError(LOCK_HELP.format(path=cfg.path)) from exc
        raise


class QdrantStore:
    """Dense search in Qdrant. Vectors are the same normalised rows as dense.npy, stored with the DOT
    distance, so scores equal the NumPy dot products (no re-normalisation drift)."""
    name = "qdrant"

    def __init__(self, client, collection: str, size: int, exact: bool, mode: str):
        self.client, self.collection, self._size, self.exact, self.mode = client, collection, size, exact, mode

    # ------------------------------------------------------------ open / build
    @classmethod
    def open(cls, cfg: QdrantConfig, vectors: np.ndarray, payloads: Sequence[dict], fp: str,
             batch_size: int = 512) -> "QdrantStore":
        """Reuse the collection for this fingerprint, or build it from the given vectors."""
        client = _connect(cfg)
        mode = "memory" if cfg.in_memory else "server" if cfg.url else "local"
        name = f"{COLLECTION_PREFIX}_{fp}"
        try:
            existing = {c.name for c in client.get_collections().collections}
            if name in existing and client.count(name, exact=True).count == len(vectors):
                log.info("Qdrant (%s): reusing collection %s (%d points)", mode, name, len(vectors))
            else:
                stale = sorted(c for c in existing if c.startswith(COLLECTION_PREFIX) and c != name)
                if mode == "local":       # the folder belongs to this index: drop its old builds
                    for old in stale:
                        client.delete_collection(old)
                elif stale:               # a shared server may hold other indexes' collections: keep them
                    log.warning("Qdrant server has other ForgeMind collections %s; not deleting them", stale)
                cls.build_collection(client, name, vectors, payloads, batch_size, index_payload=bool(cfg.url))
                log.info("Qdrant (%s): built collection %s (%d points)", mode, name, len(vectors))
        except Exception:
            client.close()
            raise
        return cls(client, name, len(vectors), cfg.exact or mode != "server", mode)

    @staticmethod
    def build_collection(client, name: str, vectors: np.ndarray, payloads: Sequence[dict] | None,
                         batch_size: int = 512, index_payload: bool = False, hnsw_m: int | None = None) -> None:
        from qdrant_client import models
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1)
        if vectors.size and not np.allclose(norms[norms > 0], 1.0, atol=1e-3):
            raise ValueError("QdrantStore expects L2-normalised vectors (DOT distance == cosine)")
        if client.collection_exists(name):
            client.delete_collection(name)
        hnsw = models.HnswConfigDiff(m=hnsw_m) if hnsw_m else None
        client.create_collection(name, vectors_config=models.VectorParams(size=int(vectors.shape[1]),
                                                                          distance=models.Distance.DOT),
                                 hnsw_config=hnsw)
        if index_payload:            # payload indexes only matter (and only exist) on the server
            for key in ("doc", "source_type", "equipment_type", "section"):
                client.create_payload_index(name, key, models.PayloadSchemaType.KEYWORD)
        n = len(vectors)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            client.upsert(name, points=models.Batch(
                ids=list(range(start, end)),
                vectors=vectors[start:end].tolist(),
                payloads=list(payloads[start:end]) if payloads is not None else None), wait=True)

    # ------------------------------------------------------------ search
    def __len__(self) -> int:
        return self._size

    @staticmethod
    def to_filter(filters: Filters | None):
        f = normalise_filters(filters)
        if not f:
            return None
        from qdrant_client import models
        return models.Filter(must=[models.FieldCondition(key=k, match=models.MatchAny(any=list(v)))
                                   for k, v in f.items()])

    def search(self, query_vec: np.ndarray, k: int, filters: Filters | None = None
               ) -> tuple[np.ndarray, np.ndarray]:
        from qdrant_client import models
        if k <= 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        # local / in-memory mode is always exact brute force and ignores search_params
        params = models.SearchParams(exact=self.exact) if self.mode == "server" else None
        res = self.client.query_points(
            self.collection, query=np.asarray(query_vec, dtype=np.float32).tolist(), limit=k,
            query_filter=self.to_filter(filters), with_payload=False, with_vectors=False, search_params=params)
        pts = res.points
        return (np.fromiter((p.id for p in pts), dtype=np.int64, count=len(pts)),
                np.fromiter((p.score for p in pts), dtype=np.float32, count=len(pts)))

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:            # closing must never mask the real error
            pass


# --------------------------------------------------------------------------- factory
def build_vector_store(backend: str, dense: DenseIndex, chunks: Sequence[Chunk], embedder: str,
                       qdrant: QdrantConfig | None = None) -> VectorStore:
    backend = backend.lower()
    if backend == "numpy":
        return NumpyStore.from_chunks(dense, chunks)
    if backend == "qdrant":
        payloads = [chunk_payload(c, i) for i, c in enumerate(chunks)]
        return QdrantStore.open(qdrant or QdrantConfig(in_memory=True), dense.vectors, payloads,
                                fingerprint(dense.vectors, chunks, embedder))
    raise ValueError(f"FM_VECTOR_BACKEND must be one of {BACKENDS}, got '{backend}'")


def describe(store: VectorStore) -> str:
    return f"qdrant ({store.mode})" if isinstance(store, QdrantStore) else store.name


def payload_counts(chunks: Iterable[Chunk]) -> dict[str, dict[str, int]]:
    """How many chunks per source_type and equipment_type (for /health and docs)."""
    out: dict[str, dict[str, int]] = {"source_type": {}, "equipment_type": {}}
    for i, c in enumerate(chunks):
        p = chunk_payload(c, i)
        for key in out:
            out[key][p[key]] = out[key].get(p[key], 0) + 1
    return out
