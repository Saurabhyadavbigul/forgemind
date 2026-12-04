"""Structure-aware chunking.

Strategy
1. Never mix two sections in one chunk (topic boundaries are kept).
2. Inside a section, split on paragraphs, then sentences, and pack greedily up
   to `chunk_size` words with `overlap` words carried into the next chunk.
3. Prefix each chunk with "<title> | <section>" (a contextual header). This
   makes short chunks like "Check the fan cover" retrievable for "motor
   overheating" because the heading carries the topic.

Runs in O(words) per document.
"""
from __future__ import annotations

import hashlib
import re
from typing import Iterable, Iterator

from forgemind.ingest.loaders import Section
from forgemind.schemas import Chunk

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")


def _units(text: str) -> list[str]:
    """Paragraphs, falling back to sentences for long paragraphs."""
    out: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if not para:
            continue
        out.extend(_SENT_SPLIT.split(para) if len(para.split()) > 120 else [para])
    return out


def chunk_sections(sections: Iterable[Section], chunk_size: int = 220, overlap: int = 40) -> Iterator[Chunk]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    counters: dict[str, int] = {}
    seen: set[str] = set()

    for sec in sections:
        words_buf: list[str] = []
        for unit in _units(sec.text):
            words = unit.split()
            if len(words) > chunk_size:
                # very long unit (e.g. a table dumped as one line): sliding windows
                if words_buf:
                    yield from _emit(sec, words_buf, counters, seen)
                step = chunk_size - overlap
                for start in range(0, len(words), step):
                    window = words[start:start + chunk_size]
                    if start + chunk_size >= len(words):
                        words_buf = window          # tail may merge with the next unit
                        break
                    yield from _emit(sec, window, counters, seen)
                continue
            if len(words_buf) + len(words) > chunk_size and words_buf:
                yield from _emit(sec, words_buf, counters, seen)
                words_buf = words_buf[-overlap:] if overlap else []
            words_buf.extend(words)
        if words_buf:
            yield from _emit(sec, words_buf, counters, seen)


def _emit(sec: Section, words: list[str], counters: dict[str, int], seen: set[str]) -> Iterator[Chunk]:
    body = " ".join(words).strip()
    if len(body) < 20:
        return
    digest = hashlib.md5(body.lower().encode()).hexdigest()   # exact-duplicate removal, O(1) lookup
    if digest in seen:
        return
    seen.add(digest)
    n = counters.get(sec.doc_id, 0)
    counters[sec.doc_id] = n + 1
    header = f"{sec.title} | {sec.heading}" if sec.heading else sec.title
    yield Chunk(
        chunk_id=f"{sec.doc_id}::{n}",
        doc_id=sec.doc_id,
        title=sec.title,
        section=sec.heading,
        page=sec.page,
        text=f"[{header}]\n{body}",
    )
