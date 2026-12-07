"""Work orders: local SQLite drafts that only a human can confirm, with JSON and PDF export.

Rules enforced in code (not in a prompt):
  * a draft may only cite chunks that a tool returned earlier in the same request (ctx.evidence);
  * `lockout_required` is computed from the safety steps and the cited passages, never taken from the LLM;
  * status moves draft -> confirmed | rejected once, through `WorkOrderStore.decide` (API / UI, a human);
    no tool can confirm an order.
There is no integration with a real CMMS: a confirmed order is a record plus an export.
"""
from __future__ import annotations

import html
import io
import json
import re
import secrets
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from forgemind.tools.context import ToolContext, ToolError
from forgemind.tools.schemas import (Cause, CitationRef, GetWorkOrderInput, WorkOrder, WorkOrderDraftInput,
                                     WorkOrderDraftOutput)

LOCKOUT = re.compile(r"lock[\s-]?out|tag[\s-]?out|\bloto\b|isolat|de-?energi[sz]|zero[\s-]energy|hazardous energy",
                     re.I)
DRAFT_BANNER = "DRAFT - NOT APPROVED. Verify against the cited manuals before any work."


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def new_id(now: datetime | None = None) -> str:
    return f"WO-{(now or _now()):%Y%m%d}-{secrets.token_hex(3)}"


class WorkOrderStore:
    """One short-lived connection per call (an open SQLite handle locks the file on Windows)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as con, con:
            con.execute("CREATE TABLE IF NOT EXISTS work_orders (id TEXT PRIMARY KEY, created_at TEXT NOT NULL, "
                        "status TEXT NOT NULL, request_id TEXT, body TEXT NOT NULL)")

    def _write(self, wo: WorkOrder, insert: bool) -> None:
        sql = ("INSERT INTO work_orders (id, created_at, status, request_id, body) VALUES (?, ?, ?, ?, ?)" if insert
               else "UPDATE work_orders SET created_at = ?, status = ?, request_id = ?, body = ? WHERE id = ?")
        vals = (wo.created_at.isoformat(), wo.status, wo.request_id, wo.model_dump_json())
        with closing(sqlite3.connect(self.path)) as con, con:
            con.execute(sql, (wo.id, *vals) if insert else (*vals, wo.id))

    def add(self, wo: WorkOrder) -> WorkOrder:
        self._write(wo, insert=True)
        return wo

    def get(self, wo_id: str) -> WorkOrder | None:
        with closing(sqlite3.connect(self.path)) as con:
            row = con.execute("SELECT body FROM work_orders WHERE id = ?", (wo_id,)).fetchone()
        return WorkOrder.model_validate_json(row[0]) if row else None

    def list(self, status: str | None = None, limit: int = 50, request_ids: list[str] | None = None
             ) -> list[WorkOrder]:
        sql, args = "SELECT body FROM work_orders WHERE 1=1", []
        if status:
            sql += " AND status = ?"
            args.append(status)
        if request_ids is not None:          # public demo: only this session's orders
            if not request_ids:
                return []
            sql += f" AND request_id IN ({','.join('?' * len(request_ids))})"
            args += request_ids
        sql += " ORDER BY created_at DESC, id DESC LIMIT ?"
        args.append(max(1, min(int(limit), 500)))
        with closing(sqlite3.connect(self.path)) as con:
            return [WorkOrder.model_validate_json(r[0]) for r in con.execute(sql, args)]

    def decide(self, wo_id: str, approve: bool, confirmed_by: str | None, reason: str | None = None) -> WorkOrder:
        """The human step: draft -> confirmed (needs a name) or rejected (needs a reason). Only once."""
        name, why = validate_decision(approve, confirmed_by, reason)
        wo = self.get(wo_id)
        if wo is None:
            raise ToolError(f"unknown work order {wo_id}")
        if wo.status != "draft":
            raise ToolError(f"work order {wo_id} is already {wo.status}")
        wo.status = "confirmed" if approve else "rejected"
        wo.confirmed_by, wo.confirmed_at, wo.decision_reason = name, _now(), why
        self._write(wo, insert=False)
        return wo


def validate_decision(approve: bool, confirmed_by: str | None, reason: str | None) -> tuple[str | None, str | None]:
    name, why = (confirmed_by or "").strip() or None, (reason or "").strip() or None
    if name and len(name) > 80:
        raise ToolError("confirmed_by must be at most 80 characters")
    if why and len(why) > 300:
        raise ToolError("the reason must be at most 300 characters")
    if approve and not name:
        raise ToolError("confirming needs the name of the person who confirms (confirmed_by)")
    if not approve and (not why or len(why) < 3):
        raise ToolError("rejecting needs a reason (at least 3 characters)")
    return name, why


# --------------------------------------------------------------------------- tools
def lockout_required(safety_steps: list[str], cited_texts: list[str], cited_types: list[str]) -> bool:
    return (any(LOCKOUT.search(s) for s in safety_steps) or any(LOCKOUT.search(t) for t in cited_texts)
            or "safety" in cited_types)


def draft_work_order(ctx: ToolContext, inp: WorkOrderDraftInput) -> WorkOrderDraftOutput:
    if ctx.store is None:
        raise ToolError("work orders are not enabled here")
    unknown = [c for c in inp.citation_chunk_ids if c not in ctx.evidence]
    if unknown:
        raise ToolError(f"cites chunks that no tool returned in this request: {unknown}. "
                        "Search first and cite only returned chunk_ids.")
    ids = list(dict.fromkeys(inp.citation_chunk_ids))
    cited = [ctx.evidence[c] for c in ids]
    lockout = lockout_required(inp.safety_steps, [p.text for p in cited], [p.equipment_type for p in cited])
    warnings = []
    if lockout and not any(LOCKOUT.search(s) for s in inp.safety_steps):
        warnings.append("Lockout/isolation is required by the cited material but no safety step says so; "
                        "add it before approving.")
    causes = []
    for c in inp.likely_causes:          # a cause stays only if every chunk it cites was returned in this request
        missing = [i for i in c.chunk_ids if i not in ctx.evidence]
        if missing:
            warnings.append(f"Dropped uncited cause: '{c.cause}' (cites {missing}, not returned by any tool)")
            continue
        causes.append(Cause(cause=c.cause, citations=[CitationRef(chunk_id=i, citation=ctx.evidence[i].citation)
                                                      for i in dict.fromkeys(c.chunk_ids)]))
    wo = WorkOrder(id=new_id(), created_at=_now(), equipment=inp.equipment, area=inp.area, symptom=inp.symptom,
                   priority=inp.priority, lockout_required=lockout, safety_steps=inp.safety_steps, steps=inp.steps,
                   parts=inp.parts, citations=[CitationRef(chunk_id=p.chunk_id, citation=p.citation) for p in cited],
                   defect_label=inp.defect_label, language=ctx.language, request_id=ctx.request_id,
                   likely_causes=causes, open_questions=inp.open_questions,
                   confidence=None if ctx.best_confidence is None else round(ctx.best_confidence, 6))
    ctx.store.add(wo)
    return WorkOrderDraftOutput(work_order=wo, warnings=warnings)


def get_work_order(ctx: ToolContext, inp: GetWorkOrderInput) -> WorkOrder:
    if ctx.store is None:
        raise ToolError("work orders are not enabled here")
    wo = ctx.store.get(inp.work_order_id)
    if wo is None:
        raise ToolError(f"unknown work order {inp.work_order_id}")
    return wo


# --------------------------------------------------------------------------- export
def export_json(wo: WorkOrder) -> bytes:
    return json.dumps(wo.model_dump(mode="json"), indent=2, ensure_ascii=False).encode("utf-8")


def _list(items: list[str], ordered: bool = True) -> str:
    if not items:
        return "<p><i>none</i></p>"
    tag = "ol" if ordered else "ul"
    return f"<{tag}>" + "".join(f"<li>{html.escape(s)}</li>" for s in items) + f"</{tag}>"


def work_order_html(wo: WorkOrder) -> str:
    e = html.escape
    banner = (f'<p style="color:#b00020"><b>{e(DRAFT_BANNER)}</b></p>' if wo.status == "draft" else
              f"<p><b>Status: {e(wo.status.upper())}</b> by {e(wo.confirmed_by or 'not given')} "
              f"at {e(wo.confirmed_at.isoformat() if wo.confirmed_at else '')}"
              + (f"<br>Reason: {e(wo.decision_reason)}" if wo.decision_reason else "") + "</p>")
    lockout = ('<p style="color:#b00020"><b>LOCKOUT / ISOLATION REQUIRED before work.</b></p>'
               if wo.lockout_required else "")
    rows = [("Equipment", wo.equipment), ("Area", wo.area or "-"), ("Priority", wo.priority),
            ("Symptom", wo.symptom), ("Defect", wo.defect_label or "-"),
            ("Retrieval confidence", "-" if wo.confidence is None else f"{wo.confidence:.4f}"),
            ("Created", wo.created_at.isoformat()), ("Request", wo.request_id)]
    table = "".join(f"<tr><td><b>{e(k)}</b></td><td>{e(str(v))}</td></tr>" for k, v in rows)
    cites = _list([f"{c.citation} ({c.chunk_id})" for c in wo.citations], ordered=False)
    causes = _list([f"{c.cause} [{'; '.join(r.citation for r in c.citations)}]" for c in wo.likely_causes],
                   ordered=False)
    return (f"<h2>Work order {e(wo.id)}</h2>{banner}{lockout}<table>{table}</table>"
            f"<h3>Likely causes</h3>{causes}"
            f"<h3>Safety steps</h3>{_list(wo.safety_steps)}<h3>Steps</h3>{_list(wo.steps)}"
            f"<h3>Parts and tools</h3>{_list(wo.parts, ordered=False)}"
            f"<h3>Open questions</h3>{_list(wo.open_questions, ordered=False)}<h3>Sources</h3>{cites}"
            "<p><small>Generated by ForgeMind from public manuals and synthetic demo logs. "
            "Not connected to any maintenance system.</small></p>")


def export_pdf(wo: WorkOrder) -> bytes:
    """A4 PDF via PyMuPDF's Story (already a dependency; flows over several pages if needed).
    Uses the built-in Latin fonts: Devanagari text would need an embedded font."""
    import pymupdf

    buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(buf)
    story = pymupdf.Story(html=work_order_html(wo), user_css="body{font-family:sans-serif;font-size:11px}"
                                                           "td{padding:2px 8px 2px 0;vertical-align:top}")
    page, where = pymupdf.paper_rect("a4"), pymupdf.paper_rect("a4") + (50, 50, -50, -50)
    more = True
    while more:
        dev = writer.begin_page(page)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()
    return buf.getvalue()
