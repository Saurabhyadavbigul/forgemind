"""Document loaders: PDF, Markdown/TXT and CSV maintenance logs.

Every loader yields `Section` objects: a run of text under one heading on one
page. The chunker then packs sections into retrieval-sized chunks, so chunk
boundaries follow the document's own structure instead of cutting mid-topic.
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

SUPPORTED = {".pdf", ".md", ".markdown", ".txt", ".csv"}


@dataclass(slots=True)
class Section:
    doc_id: str
    title: str
    heading: str
    page: int
    text: str


def doc_id_for(path: Path, root: Path | None = None) -> str:
    """Path relative to the docs folder (POSIX style), so equal file names in
    different sub-folders never collide. Falls back to the bare file name."""
    if root is not None:
        try:
            return path.resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            pass
    return path.name


def _clean(text: str) -> str:
    text = text.replace("­", "")                 # soft hyphens
    text = re.sub(r"-\n(\w)", r"\1", text)            # de-hyphenate line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------- PDF
def load_pdf(path: Path, doc_id: str | None = None) -> Iterator[Section]:
    """Detect headings by font size: spans clearly larger than body text are headings.

    One pass to find the body font size (the most common size, weighted by
    characters), one pass to emit sections. O(total spans).
    """
    import pymupdf  # local import: only needed for PDFs

    doc_id = doc_id or path.name

    doc = pymupdf.open(path)
    title = (doc.metadata or {}).get("title") or path.stem.replace("_", " ")

    sizes: Counter[float] = Counter()
    pages = []
    for page in doc:
        d = page.get_text("dict")
        pages.append(d)
        for block in d["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    sizes[round(span["size"], 1)] += len(span["text"])
    body = sizes.most_common(1)[0][0] if sizes else 10.0

    heading, buf = "", []
    for pno, d in enumerate(pages, start=1):
        for block in d["blocks"]:
            for line in block.get("lines", []):
                text = "".join(s["text"] for s in line["spans"]).strip()
                if not text:
                    continue
                size = max(s["size"] for s in line["spans"])
                bold = any(s["flags"] & 16 for s in line["spans"])
                is_heading = len(text) < 120 and (size >= body * 1.15 or (bold and size >= body and len(text) < 70))
                if is_heading and not text.endswith("."):
                    if buf:
                        yield Section(doc_id, title, heading, pno, _clean("\n".join(buf)))
                        buf = []
                    heading = text
                else:
                    buf.append(text)
        if buf:  # flush at page end so every chunk keeps an exact page number
            yield Section(doc_id, title, heading, pno, _clean("\n".join(buf)))
            buf = []
    doc.close()


# ---------------------------------------------------------------- Markdown / text
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


def load_markdown(path: Path, doc_id: str | None = None) -> Iterator[Section]:
    doc_id = doc_id or path.name
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    title = path.stem.replace("_", " ")
    stack: list[str] = []
    buf: list[str] = []

    def flush() -> Iterator[Section]:
        body = _clean("\n".join(buf))
        if body:
            yield Section(doc_id, title, " > ".join(stack[1:]) or (stack[0] if stack else ""), 1, body)
        buf.clear()

    for line in lines:
        m = _MD_HEADING.match(line)
        if m:
            yield from flush()
            level, text = len(m.group(1)), m.group(2).strip()
            if level == 1 and not stack:
                title = text
            stack[:] = stack[: level - 1] + [text]
        else:
            buf.append(line)
    yield from flush()


# ---------------------------------------------------------------- CSV maintenance logs
def load_logs_csv(path: Path, doc_id: str | None = None) -> Iterator[Section]:
    """Each log row becomes a small section so past incidents are retrievable.
    The row number is stored in `page`; citations show it as "row N"."""
    doc_id = doc_id or path.name
    with path.open(newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f), start=1):
            text = "; ".join(f"{k}: {v}" for k, v in row.items() if v)
            yield Section(doc_id, "Maintenance log (synthetic)", row.get("equipment", "log"), i, text)


def load_any(path: Path, root: Path | None = None) -> Iterator[Section]:
    suffix = path.suffix.lower()
    doc_id = doc_id_for(path, root)
    if suffix == ".pdf":
        yield from load_pdf(path, doc_id)
    elif suffix in {".md", ".markdown", ".txt"}:
        yield from load_markdown(path, doc_id)
    elif suffix == ".csv":
        yield from load_logs_csv(path, doc_id)


def iter_documents(folder: Path) -> Iterator[Path]:
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED:
            yield p
