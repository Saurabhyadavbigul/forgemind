"""ForgeMind MCP server (v2 step 6): the maintenance tools for any MCP client, over stdio.

    python -m forgemind.mcp_server            (run from the project folder, or set PYTHONPATH to it)

Tools (the same code as the agent and the API, from forgemind/tools/registry.py):
    search_manuals, lookup_maintenance_logs, detect_defect (label only), get_work_order, draft_work_order.
Confirming or rejecting a work order is NOT exposed: that stays a human step in the UI / API.

Rules this file keeps:
  * stdout carries only protocol frames: every log line goes to stderr (the SDK also points fd 1 at
    stderr while it serves, so stray prints from libraries cannot corrupt the stream);
  * models and the index load once, in a background thread started at startup, so the client handshake
    is answered at once; the first tool call waits for the warm-up, whose time is logged to stderr;
  * typed inputs (from the tools' Pydantic input models) and typed outputs (their output models);
  * a failure is a tool result with isError=true and a readable message, never an exception;
  * evidence numbering is per server session: a draft may cite only chunk_ids that a search or log lookup
    returned earlier in the same session;
  * tools that may call the LLM (search_manuals translates non-English queries) take one unit of the same
    daily limit as /ask on a public demo (FM_PUBLIC_DEMO).
"""
from __future__ import annotations

import contextlib
import copy
import logging
import sys
import threading
import time
import uuid
from collections.abc import AsyncIterator
from typing import Annotated, Any, Literal

import anyio
from mcp.server.mcpserver import MCPServer
from mcp_types import CallToolResult, TextContent, ToolAnnotations
from pydantic import BaseModel
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

from forgemind.tools.registry import MCP_TOOLS, TOOLS, run_tool
from forgemind.tools.schemas import (DefectInput, DefectOutput, GetWorkOrderInput, LogLookupInput, LogLookupOutput,
                                     SearchManualsInput, SearchManualsOutput, WorkOrder, WorkOrderDraftInput,
                                     WorkOrderDraftOutput)

log = logging.getLogger("forgemind.mcp")
MCP_TOOL_NAMES = MCP_TOOLS
WARMUP_QUERY = "pump bearing temperature high"
INSTRUCTIONS = (
    "ForgeMind: maintenance manuals, SOPs and maintenance logs of a steel plant. Search before you answer and "
    "cite passages as [n] with their citation. Work orders created here are DRAFTS: a person must confirm "
    "them in the ForgeMind UI or API; there is no tool to approve them. The bundled maintenance logs are "
    "synthetic demo data.")


# ============================================================== engine (loaded once, in the background)
class Engine:
    """The ForgeMind engine, the work-order store and this session's tool context."""

    def __init__(self) -> None:
        self.ready = threading.Event()
        self.error: str | None = None
        self.fm = self.store = self.ctx = None
        self.warmup_s: float | None = None
        self._lock = threading.Lock()          # one tool call at a time: the context is shared

    def start(self) -> None:
        threading.Thread(target=self._load, name="forgemind-warmup", daemon=True).start()

    def _load(self) -> None:
        t0 = time.perf_counter()
        try:
            from forgemind.agent.pipeline import ForgeMind
            from forgemind.tools import ToolContext, WorkOrderStore
            with contextlib.redirect_stdout(sys.stderr):     # model loaders sometimes print
                fm = ForgeMind.from_settings()
                store = WorkOrderStore(fm.s.work_orders_db)
                # one search on a throwaway context: embedder + reranker are warm before the first real call
                run_tool("search_manuals", ToolContext(fm, None, request_id="warmup"),
                         {"query": WARMUP_QUERY, "k": 1})
            self.fm, self.store = fm, store
            self.ctx = ToolContext(fm, store, request_id=f"mcp-{uuid.uuid4().hex[:8]}")
            self.warmup_s = round(time.perf_counter() - t0, 2)
            log.info("ForgeMind warm-up done in %.2f s: %d chunks, embedder %s, reranker %s, llm %s, demo %s",
                     self.warmup_s, len(fm.retriever.kb.chunks), fm.embedder.name,
                     getattr(fm.retriever.reranker, "name", "none"), fm.llm.provider, fm.s.public_demo)
        except Exception as exc:                      # reported to every tool call, never crashes the server
            log.exception("ForgeMind warm-up failed")
            self.error = f"ForgeMind failed to start ({type(exc).__name__}: {exc})"
        finally:
            self.ready.set()

    def call(self, name: str, args: dict) -> CallToolResult:
        self.ready.wait()
        if self.error:
            return error_result(self.error)
        tool = TOOLS[name]
        if tool.calls_llm and self.fm.limiter is not None and not self.fm.limiter.try_acquire():
            from forgemind.agent.pipeline import LIMIT_TEXT
            return error_result(LIMIT_TEXT)
        with self._lock:
            res = run_tool(name, self.ctx, {k: v for k, v in args.items() if v is not None})
        log.info("tool %s ok=%s %.0f ms", name, res.ok, res.ms)
        if not res.ok:
            return error_result(res.error or "failed")
        return CallToolResult(content=[TextContent(type="text", text=summary(name, res.output))],
                              structured_content=res.output)


ENGINE = Engine()


def error_result(message: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=f"Error: {message}")], is_error=True)


# ============================================================== readable text next to the structured output
def summary(name: str, out: dict) -> str:
    """Short text for the model, always with the citations; the full typed result is in structuredContent."""
    if name == "search_manuals":
        lines = [f"[{p['n']}] {p['citation']} (chunk_id {p['chunk_id']}, score {p['score']})\n{p['text']}"
                 for p in out["passages"]]
        head = (f"{len(out['passages'])} passages, confidence {out['confidence']}"
                + (" - BELOW THRESHOLD: the manuals probably do not cover this." if out["below_threshold"] else ""))
        return head + "\n\n" + "\n\n".join(lines)
    if name == "lookup_maintenance_logs":
        note = " (SYNTHETIC demo data)" if out["synthetic"] else ""
        rows = [f"{('[' + str(r['n']) + '] ') if r.get('n') else ''}Maintenance log {r['log_id']} "
                f"({r['date']}, {r['equipment']}, {r['area']}): {r['symptom']} -> root cause {r['root_cause']}; "
                f"action {r['action']}" + (f" (chunk_id {r['chunk_id']})" if r.get("chunk_id") else "")
                for r in out["records"]]
        return f"{len(out['records'])} of {out['total_matches']} matching log rows from {out['source']}{note}\n" \
               + "\n".join(rows)
    if name == "detect_defect":
        if not out.get("label"):
            return f"No defect identified. Known labels: {', '.join(out['known_labels'])}"
        return (f"Defect: {out['label']} (source: {out['source']}). No manual is cited yet: call search_manuals "
                f"with query '{out['query_hint']}' to get the SOP passages to cite.")
    wo = out["work_order"] if name == "draft_work_order" else out
    cites = "; ".join(f"{c['citation']} ({c['chunk_id']})" for c in wo["citations"])
    text = (f"Work order {wo['id']} - status {wo['status'].upper()}"
            + (" - LOCKOUT / ISOLATION REQUIRED" if wo["lockout_required"] else "")
            + f"\nEquipment: {wo['equipment']}; priority {wo['priority']}; symptom: {wo['symptom']}\nSources: {cites}")
    if name == "draft_work_order":
        text += "\nThis is a DRAFT. A person must confirm or reject it in the ForgeMind UI or API."
        if out.get("warnings"):
            text += "\nWarnings: " + " | ".join(out["warnings"])
    return text


# ============================================================== typed signatures from the tools' input models
def arg(model: type[BaseModel], field: str) -> FieldInfo:
    """The model's own field (description, bounds), usable inside Annotated (no default there)."""
    info = copy.copy(model.model_fields[field])
    info.default, info.default_factory = PydanticUndefined, None
    return info


def _out(model: type[BaseModel]) -> Any:
    return Annotated[CallToolResult, model]


async def _run(name: str, args: dict) -> CallToolResult:
    return await anyio.to_thread.run_sync(ENGINE.call, name, args)


SourceType = Literal["manual", "sop", "log"]
EquipmentType = Literal["motor", "pump", "compressed_air", "safety", "defect", "other"]
Priority = Literal["low", "medium", "high", "critical"]
S, L, D, G, W = SearchManualsInput, LogLookupInput, DefectInput, GetWorkOrderInput, WorkOrderDraftInput
READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)


@contextlib.asynccontextmanager
async def lifespan(_server: MCPServer) -> AsyncIterator[None]:
    log.info("ForgeMind MCP server starting; loading models in the background")
    ENGINE.start()
    yield


mcp = MCPServer("forgemind", title="ForgeMind maintenance tools", version="2.0", instructions=INSTRUCTIONS,
                lifespan=lifespan, log_level="INFO")


@mcp.tool(description=TOOLS["search_manuals"].description, annotations=READ_ONLY)
async def search_manuals(
        query: Annotated[str, arg(S, "query")],
        k: Annotated[int, arg(S, "k")] = 5,
        source_type: Annotated[list[SourceType] | None, arg(S, "source_type")] = None,
        equipment_type: Annotated[list[EquipmentType] | None, arg(S, "equipment_type")] = None,
) -> _out(SearchManualsOutput):
    return await _run("search_manuals", {"query": query, "k": k, "source_type": source_type,
                                         "equipment_type": equipment_type})


@mcp.tool(description=TOOLS["lookup_maintenance_logs"].description, annotations=READ_ONLY)
async def lookup_maintenance_logs(
        equipment: Annotated[str | None, arg(L, "equipment")] = None,
        symptom: Annotated[str | None, arg(L, "symptom")] = None,
        area: Annotated[str | None, arg(L, "area")] = None,
        limit: Annotated[int, arg(L, "limit")] = 5,
) -> _out(LogLookupOutput):
    return await _run("lookup_maintenance_logs", {"equipment": equipment, "symptom": symptom, "area": area,
                                                  "limit": limit})


@mcp.tool(description="Validate a steel surface defect type named by the user (NEU classes, e.g. 'scratches') "
                      "and get the search hint for its SOP. Images are not accepted over MCP.",
          annotations=READ_ONLY)
async def detect_defect(defect_label: Annotated[str, arg(D, "defect_label")]) -> _out(DefectOutput):
    return await _run("detect_defect", {"defect_label": defect_label})


@mcp.tool(description=TOOLS["get_work_order"].description + " Shows its status (draft / confirmed / rejected).",
          annotations=READ_ONLY)
async def get_work_order(work_order_id: Annotated[str, arg(G, "work_order_id")]) -> _out(WorkOrder):
    return await _run("get_work_order", {"work_order_id": work_order_id})


class CauseArg(BaseModel):
    cause: str
    chunk_ids: list[str]


@mcp.tool(description=TOOLS["draft_work_order"].description + " The chunk_ids must come from search_manuals or "
                      "lookup_maintenance_logs results earlier in this MCP session.",
          annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False,
                                      open_world_hint=False))
async def draft_work_order(
        equipment: Annotated[str, arg(W, "equipment")],
        symptom: Annotated[str, arg(W, "symptom")],
        priority: Annotated[Priority, arg(W, "priority")],
        steps: Annotated[list[str], arg(W, "steps")],
        citation_chunk_ids: Annotated[list[str], arg(W, "citation_chunk_ids")],
        safety_steps: Annotated[list[str] | None, arg(W, "safety_steps")] = None,
        parts: Annotated[list[str] | None, arg(W, "parts")] = None,
        likely_causes: Annotated[list[CauseArg] | None, arg(W, "likely_causes")] = None,
        open_questions: Annotated[list[str] | None, arg(W, "open_questions")] = None,
        area: Annotated[str | None, arg(W, "area")] = None,
        defect_label: Annotated[str | None, arg(W, "defect_label")] = None,
) -> _out(WorkOrderDraftOutput):
    return await _run("draft_work_order", {
        "equipment": equipment, "symptom": symptom, "priority": priority, "steps": steps,
        "citation_chunk_ids": citation_chunk_ids, "safety_steps": safety_steps, "parts": parts,
        "likely_causes": [c.model_dump() for c in likely_causes] if likely_causes else None,
        "open_questions": open_questions, "area": area, "defect_label": defect_label})


def main() -> None:
    logging.basicConfig(stream=sys.stderr, level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    mcp.run("stdio")


if __name__ == "__main__":
    main()
