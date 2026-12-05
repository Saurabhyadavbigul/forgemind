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
MARGIN = 0.10            # top / bottom share of the page where running headers and footers live
_JUNK_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f­-]")   # control, soft hyphen, private-use glyphs
_DOT_LEADER = re.compile(r"(?:\.\s?){6,}")                               # table-of-contents ". . . . 42"
_NUMBERISH = re.compile(r"^[\W\d_]*$")                                    # page numbers, bullets, ")"
_ROMAN = re.compile(r"^[ivxlc]{1,6}$")


def _line_text(spans: list[dict]) -> str:
    return " ".join(_JUNK_CHARS.sub("", "".join(s["text"] for s in spans)).split())


def _margin_key(text: str) -> str:
    """Normalise a margin line to its letters only, so "12 | Pump Sourcebook",
    "13|Pump Sourcebook", "PUMP SOURCEBOOK 14" and "iv | Pump Sourcebook" all match.
    A leading / trailing roman-numeral page number (front matter) is dropped too."""
    words = re.findall(r"[a-z]+", text.lower())
    if len(words) > 1 and _ROMAN.match(words[0]):
        words = words[1:]
    if len(words) > 1 and _ROMAN.match(words[-1]):
        words = words[:-1]
    return "".join(words)


def _in_margin(line: dict, height: float) -> bool:
    y0, y1 = line["bbox"][1] / height, line["bbox"][3] / height
    return y1 <= MARGIN or y0 >= 1 - MARGIN


def _is_valid_heading(text: str) -> bool:
    return sum(ch.isalpha() for ch in text) >= 3 and not _NUMBERISH.match(text)


def _is_bold(span: dict) -> bool:
    return bool(span["flags"] & 16) or "bold" in span.get("font", "").lower()


def load_pdf(path: Path, doc_id: str | None = None) -> Iterator[Section]:
    """Detect headings by font size and weight, and drop page furniture.

    Pass 1: body font size (most common size, weighted by characters) and the
    text of lines in the top/bottom page margins. Margin text that repeats on
    several pages (running headers/footers, "12 | Sourcebook") and number-only
    margin lines (page numbers) are removed.
    Pass 2: emit sections. A heading is a short line in a larger font, or a fully
    bold line; consecutive heading lines are merged (multi-line titles); a bold
    lead-in like "Dryers. When air leaves..." becomes the heading "Dryers" with
    the rest kept as body text. O(total spans).
    """
    import pymupdf  # local import: only needed for PDFs

    doc_id = doc_id or path.name

    doc = pymupdf.open(path)
    try:
        if doc.needs_pass:
            raise ValueError("encrypted PDF (password required)")
        yield from _pdf_sections(doc, path, doc_id)
    finally:
        doc.close()                     # always release the file (Windows keeps it locked otherwise)


def _pdf_sections(doc, path: Path, doc_id: str) -> Iterator[Section]:
    title = (doc.metadata or {}).get("title") or path.stem.replace("_", " ")

    sizes: Counter[float] = Counter()
    margin_pages: Counter[str] = Counter()
    pages = []
    for page in doc:
        d = page.get_text("dict")
        pages.append((d, page.rect.height))
        seen: set[str] = set()
        for block in d["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    sizes[round(span["size"], 1)] += len(span["text"])
                if _in_margin(line, page.rect.height):
                    seen.add(_margin_key(_line_text(line["spans"])))
        margin_pages.update(seen)
    body = sizes.most_common(1)[0][0] if sizes else 10.0
    min_repeat = max(3, int(0.05 * len(pages)))
    running = {k for k, n in margin_pages.items() if k and n >= min_repeat}

    heading, buf, prev_heading = "", [], False
    for pno, (d, height) in enumerate(pages, start=1):
        prev_heading = False
        for block in d["blocks"]:
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                text = _line_text(spans)
                if not text or _DOT_LEADER.search(text):
                    continue
                if _in_margin(line, height) and (_NUMBERISH.match(text) or _margin_key(text) in running):
                    continue                                   # running header / footer / page number
                if _NUMBERISH.match(text) and len(text) <= 6:
                    continue                                   # stray page number or bullet glyph

                size = max(s["size"] for s in spans)
                all_bold = all(_is_bold(s) for s in spans)
                run_in = None
                if not all_bold and _is_bold(spans[0]):        # "Dryers. When air leaves ..."
                    lead = _line_text([spans[0]])
                    if lead[-1:] in ".:" and 3 <= len(lead) <= 60 and _is_valid_heading(lead):
                        run_in = lead.rstrip(".:").strip()
                is_heading = (run_in is None and len(text) < 120 and not text.endswith(".")
                              and (size >= body * 1.15 or (all_bold and size >= body and len(text) < 70))
                              and _is_valid_heading(text))

                if is_heading or run_in:
                    if buf:
                        yield Section(doc_id, title, heading, pno, _clean("\n".join(buf)))
                        buf = []
                    if is_heading and prev_heading and len(heading) + len(text) < 150:
                        heading = f"{heading} {text}"          # second line of a multi-line heading
                    else:
                        heading = run_in or text
                    if run_in:
                        rest = _line_text(spans[1:])
                        if rest:
                            buf.append(rest)
                    prev_heading = is_heading
                else:
                    buf.append(text)
                    prev_heading = False
        if buf:  # flush at page end so every chunk keeps an exact page number
            yield Section(doc_id, title, heading, pno, _clean("\n".join(buf)))
            buf = []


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
