"""lookup_maintenance_logs: structured search over the maintenance-log CSV.

The CSV is the same file the index was built from (FM_LOGS_PATH, else the first CSV with a log_id column in
the docs folder). Rows that are also chunks in the index are added to the request's evidence, so a work-order
draft can cite them. The bundled rows are synthetic demo data; the output says so.
"""
from __future__ import annotations

import csv
import re
from datetime import date
from functools import lru_cache
from pathlib import Path

from forgemind.agent.guardrails import content_words
from forgemind.config import ROOT, SAMPLE_DOCS_DIR, Settings
from forgemind.tools.context import ToolContext, ToolError
from forgemind.tools.schemas import LogLookupInput, LogLookupOutput, LogRecord

LOG_COLUMNS = {"log_id", "date", "equipment", "area", "symptom", "root_cause", "action", "downtime_hours", "note"}


def find_logs_csv(settings: Settings) -> Path | None:
    if settings.logs_path is not None:
        return settings.logs_path if settings.logs_path.exists() else None
    for folder in (settings.docs_dir, ROOT / SAMPLE_DOCS_DIR):
        if folder.is_dir():
            for p in sorted(folder.rglob("*.csv")):
                with p.open(newline="", encoding="utf-8") as f:
                    if LOG_COLUMNS <= set(next(csv.reader(f), [])):
                        return p
    return None


@lru_cache(maxsize=4)
def _load(path: str, mtime: float) -> tuple[dict, ...]:
    with open(path, newline="", encoding="utf-8") as f:
        return tuple({**row, "_row": i} for i, row in enumerate(csv.DictReader(f), start=1))


def load_rows(path: Path) -> tuple[dict, ...]:
    return _load(str(path), path.stat().st_mtime)


def _stem(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def _words(text: str) -> set[str]:
    return {_stem(w) for w in content_words(text)}


def _contains(haystack: str, needle: str) -> bool:
    """Substring, or every word of the needle in the haystack (word order free)."""
    h, n = haystack.lower(), needle.lower()
    return n in h or all(re.search(rf"\b{re.escape(_stem(w))}", h) for w in n.split())


def lookup_maintenance_logs(ctx: ToolContext, inp: LogLookupInput) -> LogLookupOutput:
    path = find_logs_csv(ctx.fm.s)
    if path is None:
        raise ToolError("no maintenance-log CSV found (set FM_LOGS_PATH)")
    rows = load_rows(path)
    want = _words(inp.symptom) if inp.symptom else set()
    scored = []
    for row in rows:
        if inp.equipment and not _contains(row.get("equipment", ""), inp.equipment):
            continue
        if inp.area and not _contains(row.get("area", ""), inp.area):
            continue
        overlap = len(want & _words(" ".join(row.get(k, "") for k in ("symptom", "root_cause", "action"))))
        if want and overlap == 0:
            continue
        scored.append((overlap, row.get("date", ""), row))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)       # best overlap, then most recent

    chunks = {c.page: c for c in ctx.fm.retriever.kb.chunks if Path(c.doc_id).name == path.name}
    records = []
    for overlap, _, row in scored[: inp.limit]:
        chunk = chunks.get(row["_row"])
        passage = ctx.add_evidence(chunk, float(overlap)) if chunk else None
        records.append(LogRecord(
            log_id=row["log_id"], date=date.fromisoformat(row["date"]), equipment=row["equipment"],
            area=row["area"], symptom=row["symptom"], root_cause=row["root_cause"], action=row["action"],
            downtime_hours=float(row["downtime_hours"] or 0), note=row.get("note", ""),
            n=passage.n if passage else None, chunk_id=chunk.chunk_id if chunk else None))
    return LogLookupOutput(records=records, total_matches=len(scored),
                           synthetic=any("synthetic" in r.get("note", "").lower() for r in rows),
                           source=path.name)
