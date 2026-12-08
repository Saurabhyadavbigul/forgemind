"""One registry for every caller (LangGraph agent, MCP server, API): a tool is defined once.

    run_tool("search_manuals", ctx, {"query": "pump cavitation"}) -> ToolResult(ok, output | error, ms)
    openai_tools(AGENT_TOOLS)  -> [{"type": "function", "function": {name, description, parameters}}]

Bad arguments, unknown tools and expected failures come back as ToolResult(ok=False, error=...), so an
LLM can read the error and try again; they are never raised to the caller.
"""
from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from forgemind.tools.answer import answer_from_manuals
from forgemind.tools.context import ToolContext, ToolError
from forgemind.tools.defect import detect_defect
from forgemind.tools.logs import lookup_maintenance_logs
from forgemind.tools.schemas import (AnswerInput, AnswerOutput, DefectInput, DefectOutput, GetWorkOrderInput,
                                     LogLookupInput, LogLookupOutput, SearchManualsInput, SearchManualsOutput,
                                     WorkOrder, WorkOrderDraftInput, WorkOrderDraftOutput)
from forgemind.tools.search import search_manuals
from forgemind.tools.work_orders import draft_work_order, get_work_order

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    fn: Callable[[ToolContext, Any], BaseModel]
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    calls_llm: bool = False          # may spend LLM quota (translation / answer)


@dataclass
class ToolResult:
    name: str
    ok: bool
    output: dict | None = None
    error: str | None = None
    ms: float = 0.0

    def to_dict(self) -> dict:
        return {"name": self.name, "ok": self.ok, "output": self.output, "error": self.error, "ms": self.ms}


TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("search_manuals",
         "Search the equipment manuals, SOPs and maintenance logs. Returns numbered passages with citations "
         "and a confidence; below_threshold=true means the manuals probably do not cover the question.",
         search_manuals, SearchManualsInput, SearchManualsOutput, calls_llm=True),
    Tool("lookup_maintenance_logs",
         "Find past maintenance-log entries by equipment, symptom and plant area (most relevant and recent "
         "first). The bundled logs are synthetic demo data.",
         lookup_maintenance_logs, LogLookupInput, LogLookupOutput),
    Tool("detect_defect",
         "Identify a steel surface defect from an uploaded image (if a model is installed) or validate a "
         "defect type the user named. Returns a search hint for the matching SOP.",
         detect_defect, DefectInput, DefectOutput),
    Tool("answer_from_manuals",
         "Answer a maintenance question end to end from the manuals with [n] citations, or refuse when the "
         "manuals do not cover it.",
         answer_from_manuals, AnswerInput, AnswerOutput, calls_llm=True),
    Tool("draft_work_order",
         "Create a DRAFT work order from evidence returned earlier in this request. It must cite chunk_ids "
         "from search or log results. A human must approve it; this tool cannot.",
         draft_work_order, WorkOrderDraftInput, WorkOrderDraftOutput),
    Tool("get_work_order", "Read a work order by id.", get_work_order, GetWorkOrderInput, WorkOrder),
]}

AGENT_TOOLS = ("search_manuals", "lookup_maintenance_logs", "detect_defect", "draft_work_order")
MCP_TOOLS = ("search_manuals", "lookup_maintenance_logs", "detect_defect", "get_work_order", "draft_work_order")


def _validation_message(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors()[:5]:
        loc = ".".join(str(x) for x in err["loc"]) or "input"
        parts.append(f"{loc}: {err['msg']}")
    return "invalid arguments: " + "; ".join(parts)


def run_tool(name: str, ctx: ToolContext, args: dict | str | None) -> ToolResult:
    t0 = time.perf_counter()

    def done(**kw) -> ToolResult:
        return ToolResult(name=name, ms=round((time.perf_counter() - t0) * 1000, 2), **kw)

    tool = TOOLS.get(name)
    if tool is None:
        return done(ok=False, error=f"unknown tool '{name}'; available: {', '.join(TOOLS)}")
    try:
        inp = (tool.input_model.model_validate_json(args) if isinstance(args, str)
               else tool.input_model.model_validate(args or {}))
    except ValidationError as exc:
        return done(ok=False, error=_validation_message(exc))
    try:
        out = tool.fn(ctx, inp)
    except ToolError as exc:
        return done(ok=False, error=str(exc))
    except Exception as exc:          # a tool bug must not crash the agent loop
        log.exception("tool %s failed", name)
        return done(ok=False, error=f"internal error in {name} ({type(exc).__name__})")
    return done(ok=True, output=out.model_dump(mode="json"))


# --------------------------------------------------------------------------- JSON schemas for LLM tool calling
def _inline(schema: dict) -> dict:
    """Resolve $ref/$defs and drop titles: some tool-call parsers reject references."""
    defs = schema.get("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                target = walk(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
                rest = {k: walk(v) for k, v in node.items() if k != "$ref"}
                return {**target, **rest}
            return {k: walk(v) for k, v in node.items() if k not in ("$defs", "title")}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


def input_schema(name: str) -> dict:
    schema = _inline(TOOLS[name].input_model.model_json_schema())
    schema.setdefault("type", "object")
    return schema


def openai_tools(names: tuple[str, ...] | list[str] = AGENT_TOOLS) -> list[dict]:
    return [{"type": "function", "function": {"name": n, "description": TOOLS[n].description,
                                              "parameters": input_schema(n)}} for n in names]
