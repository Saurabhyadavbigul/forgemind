"""Knowledge base = chunks + dense index + BM25 index, built once and loaded fast."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from forgemind.config import ROOT, Settings
from forgemind.ingest.chunker import chunk_sections
from forgemind.ingest.loaders import iter_documents, load_any
from forgemind.retrieval.embeddings import Embedder
from forgemind.retrieval.indexes import BM25Index, DenseIndex
from forgemind.schemas import Chunk

log = logging.getLogger(__name__)


def _path_key(p: Path) -> str:
    """Docs folder as stored in meta.json: relative to the repo when possible (portable)."""
    p = Path(p).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def build_params(docs_dir: Path, settings: Settings) -> dict:
    return {"docs_dir": _path_key(docs_dir), "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap}


class KnowledgeBase:
    def __init__(self, chunks: list[Chunk], dense: DenseIndex, bm25: BM25Index, embedder_name: str,
                 params: dict | None = None):
        self.chunks = chunks
        self.dense = dense
        self.bm25 = bm25
        self.embedder_name = embedder_name
        self.params = params or {}          # docs_dir, chunk_size, chunk_overlap used for the build

    # ------------------------------------------------------------ build
    @classmethod
    def build(cls, docs_dir: Path, embedder: Embedder, settings: Settings) -> "KnowledgeBase":
        t0 = time.perf_counter()
        sections = (s for p in iter_documents(docs_dir) for s in load_any(p, docs_dir))
        chunks = list(chunk_sections(sections, settings.chunk_size, settings.chunk_overlap))
        if not chunks:
            raise ValueError(f"No documents found in {docs_dir}")
        texts = [c.text for c in chunks]
        dense = DenseIndex(embedder.embed_documents(texts))
        bm25 = BM25Index().fit(texts)
        log.info("Built KB: %d chunks from %s in %.1fs", len(chunks), docs_dir, time.perf_counter() - t0)
        return cls(chunks, dense, bm25, embedder.name, build_params(docs_dir, settings))

    # ------------------------------------------------------------ persistence
    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        self.dense.save(folder / "dense.npy")
        self.bm25.save(folder)
        (folder / "meta.json").write_text(json.dumps(
            {"embedder": self.embedder_name, "n_chunks": len(self.chunks), "built_at": time.time(), **self.params},
            indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path, expected_embedder: str | None = None) -> "KnowledgeBase":
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if expected_embedder and meta["embedder"] != expected_embedder:
            raise RuntimeError(
                f"Index was built with '{meta['embedder']}' but the app is using '{expected_embedder}'. "
                "Rebuild it: python scripts/build_index.py")
        with (folder / "chunks.jsonl").open(encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f]
        params = {k: meta[k] for k in ("docs_dir", "chunk_size", "chunk_overlap") if k in meta}
        return cls(chunks, DenseIndex.load(folder / "dense.npy"), BM25Index.load(folder), meta["embedder"], params)

    @staticmethod
    def exists(folder: Path) -> bool:
        return (folder / "meta.json").exists()

    @staticmethod
    def stale_reason(folder: Path, settings: Settings) -> str | None:
        """Why the saved index no longer matches the current settings (None = up to date)."""
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        want = build_params(settings.docs_dir, settings)
        diffs = [f"{k}: index={meta.get(k)!r} settings={v!r}" for k, v in want.items() if meta.get(k) != v]
        return "; ".join(diffs) or None
