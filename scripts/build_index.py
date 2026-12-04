"""Build (or rebuild) the knowledge base index.

    python scripts/build_index.py                       # uses FM_DOCS_DIR from .env
    python scripts/build_index.py --docs data/raw       # index real PDFs
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forgemind.config import get_settings                  # noqa: E402
from forgemind.retrieval.embeddings import build_embedder  # noqa: E402
from forgemind.retrieval.knowledge_base import KnowledgeBase  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    s = get_settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=Path, default=s.docs_dir)
    ap.add_argument("--out", type=Path, default=s.index_dir)
    args = ap.parse_args()

    embedder = build_embedder(s.embedder, s.embed_model)
    kb = KnowledgeBase.build(args.docs, embedder, s)
    kb.save(args.out)
    docs = sorted({c.doc_id for c in kb.chunks})
    print(f"Indexed {len(kb.chunks)} chunks from {len(docs)} documents with {embedder.name} -> {args.out}")
    for d in docs:
        print(f"  - {d}: {sum(c.doc_id == d for c in kb.chunks)} chunks")


if __name__ == "__main__":
    main()
