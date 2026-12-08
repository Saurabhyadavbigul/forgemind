"""MCP server (v2 step 6): a real Python MCP client starts `python -m forgemind.mcp_server` over stdio
(offline settings, fake agent LLM, no network), lists the tools and calls them, checking the typed schemas,
the citations, the error results and that stdout carries nothing but protocol frames."""
import sys

import anyio
import pytest

pytest.importorskip("mcp")

import mcp.client.stdio as mcp_stdio  # noqa: E402
from mcp import Client, StdioServerParameters  # noqa: E402
from mcp.client.stdio import get_default_environment, stdio_client  # noqa: E402

from forgemind.config import ROOT  # noqa: E402
from forgemind.tools import MCP_TOOLS  # noqa: E402
from forgemind.tools.schemas import (DefectOutput, LogLookupOutput, SearchManualsOutput, WorkOrder,  # noqa: E402
                                     WorkOrderDraftOutput)


@pytest.fixture(scope="module")
def server_env(settings, engine, tmp_path_factory):
    """Env for the server process: the session's offline index (already built by `engine`) and temp DBs."""
    tmp = tmp_path_factory.mktemp("mcp")
    env = {**get_default_environment(), "PYTHONPATH": str(ROOT), "FM_SKIP_DOTENV": "1", "FM_EMBEDDER": "hashing",
           "FM_RERANKER": "lexical", "FM_LLM_PROVIDER": "offline", "FM_AGENT_FAKE_LLM": "1",
           "FM_DOCS_DIR": str(settings.docs_dir), "FM_INDEX_DIR": str(settings.index_dir),
           "FM_METRICS_DB": str(tmp / "metrics.sqlite"), "FM_WORK_ORDERS_DB": str(tmp / "work_orders.sqlite"),
           "FM_AGENT_DB": str(tmp / "agent.sqlite")}
    return env, tmp


def _session(env, tmp, body, monkeypatch):
    """Run `body(client)` against a fresh server process; returns (body result, stdout lines that were not
    protocol frames, stderr). The client parses every stdout line with _parse_line: wrapping it records
    each line that is not JSON-RPC (the client itself would only log and skip it)."""
    errors: list[Exception] = []
    stderr_path = tmp / "server_stderr.log"
    original = mcp_stdio._parse_line

    def recording_parse(line):
        parsed = original(line)
        if isinstance(parsed, Exception):
            errors.append(parsed)
        return parsed
    monkeypatch.setattr(mcp_stdio, "_parse_line", recording_parse)

    async def main():
        params = StdioServerParameters(command=sys.executable, args=["-m", "forgemind.mcp_server"], env=env,
                                       cwd=str(ROOT))
        with open(stderr_path, "w", encoding="utf-8") as errlog:
            async with Client(stdio_client(params, errlog=errlog), read_timeout_seconds=120) as client:
                return await body(client)

    result = anyio.run(main)
    return result, errors, stderr_path.read_text(encoding="utf-8", errors="replace")


def test_stdio_server_lists_and_calls_tools(server_env, monkeypatch):
    env, tmp = server_env

    async def body(c):
        out = {"tools": (await c.list_tools()).tools}
        out["search"] = await c.call_tool("search_manuals", {"query": "pump cavitation crackling noise", "k": 4,
                                                             "source_type": ["manual"]})
        ids = [p["chunk_id"] for p in out["search"].structured_content["passages"]]
        out["draft"] = await c.call_tool("draft_work_order", {
            "equipment": "Cooling water pump", "symptom": "crackling noise, low discharge pressure",
            "priority": "high", "steps": ["Clean the suction strainer"], "citation_chunk_ids": ids[:2],
            "safety_steps": ["Isolate and lock out the pump motor"],
            "likely_causes": [{"cause": "Clogged suction strainer", "chunk_ids": ids[:1]},
                              {"cause": "Invented cause", "chunk_ids": ["not-returned"]}]})
        wo_id = out["draft"].structured_content["work_order"]["id"]
        out["get"] = await c.call_tool("get_work_order", {"work_order_id": wo_id})
        out["logs"] = await c.call_tool("lookup_maintenance_logs", {"equipment": "pump", "limit": 3})
        out["defect"] = await c.call_tool("detect_defect", {"defect_label": "scratches"})
        out["bad_cite"] = await c.call_tool("draft_work_order", {
            "equipment": "pump", "symptom": "noise", "priority": "low", "steps": ["x"],
            "citation_chunk_ids": ["never-returned"]})
        out["bad_args"] = await c.call_tool("search_manuals", {"query": "pump", "k": 99})
        out["bad_label"] = await c.call_tool("detect_defect", {"defect_label": "rust_on_moon"})
        out["confirm"] = await c.call_tool("confirm_work_order", {"work_order_id": wo_id})
        return out

    out, transport_errors, stderr = _session(env, tmp, body, monkeypatch)

    # stdout carried only protocol frames; logs (with the warm-up time) went to stderr
    assert transport_errors == []
    assert "warm-up done in" in stderr

    # tool list: exactly the read-only tools + draft, typed both ways; nothing can confirm or decide
    tools = {t.name: t for t in out["tools"]}
    assert set(tools) == set(MCP_TOOLS) == {"search_manuals", "lookup_maintenance_logs", "detect_defect",
                                            "get_work_order", "draft_work_order"}
    assert not any(w in n for n in tools for w in ("confirm", "decide", "approve", "reject"))
    assert all(t.input_schema["type"] == "object" and t.output_schema for t in tools.values())
    search_in = tools["search_manuals"].input_schema["properties"]
    assert search_in["source_type"]["anyOf"][0]["items"]["enum"] == ["manual", "sop", "log"]
    assert "pump" in search_in["equipment_type"]["anyOf"][0]["items"]["enum"]
    assert search_in["k"]["maximum"] == 8 and tools["search_manuals"].input_schema["required"] == ["query"]
    assert set(tools["detect_defect"].input_schema["properties"]) == {"defect_label"}        # no image over MCP
    assert tools["search_manuals"].annotations.read_only_hint is True
    assert tools["draft_work_order"].annotations.read_only_hint is False
    assert set(tools["draft_work_order"].output_schema["properties"]) >= {"work_order", "needs_confirmation"}

    # search: typed output, filter applied, every passage cited in the text as [n] + citation
    s = out["search"]
    assert not s.is_error
    res = SearchManualsOutput.model_validate(s.structured_content)
    assert res.passages and all(p.source_type == "manual" for p in res.passages)
    text = s.content[0].text
    for p in res.passages:
        assert p.citation and f"[{p.n}] {p.citation}" in text and p.chunk_id in text

    # draft: stays a DRAFT, cites the returned chunks, drops the uncited cause
    d = out["draft"]
    assert not d.is_error
    draft = WorkOrderDraftOutput.model_validate(d.structured_content)
    wo = draft.work_order
    assert wo.status == "draft" and draft.needs_confirmation and wo.confirmed_by is None
    assert [c.chunk_id for c in wo.citations] == [p.chunk_id for p in res.passages[:2]]
    assert all(c.citation for c in wo.citations) and wo.lockout_required
    assert [c.cause for c in wo.likely_causes] == ["Clogged suction strainer"]
    assert any("Dropped uncited cause" in w for w in draft.warnings)
    assert "DRAFT" in d.content[0].text and wo.citations[0].citation in d.content[0].text

    g = WorkOrder.model_validate(out["get"].structured_content)
    assert g.id == wo.id and g.status == "draft"

    logs = LogLookupOutput.model_validate(out["logs"].structured_content)
    assert logs.records and logs.synthetic and "SYNTHETIC" in out["logs"].content[0].text
    assert all(f"Maintenance log {r.log_id}" in out["logs"].content[0].text for r in logs.records)

    defect = DefectOutput.model_validate(out["defect"].structured_content)
    assert defect.label == "scratches" and defect.source == "manual" and defect.query_hint

    # failures are error results with a readable message, never a crash
    assert out["bad_cite"].is_error and "never-returned" in out["bad_cite"].content[0].text
    assert out["bad_args"].is_error and "k" in out["bad_args"].content[0].text
    assert out["bad_label"].is_error and "unknown defect label" in out["bad_label"].content[0].text
    assert out["confirm"].is_error and "confirm_work_order" in out["confirm"].content[0].text


def test_public_demo_limit_applies_to_llm_tools(server_env, monkeypatch):
    env, tmp = server_env
    env = {**env, "FM_PUBLIC_DEMO": "1", "FM_DEMO_MAX_REQUESTS_PER_DAY": "1",
           "FM_METRICS_DB": str(tmp / "metrics_demo.sqlite")}

    async def body(c):
        first = await c.call_tool("search_manuals", {"query": "conveyor belt slipping"})
        second = await c.call_tool("search_manuals", {"query": "motor overheating"})
        logs = await c.call_tool("lookup_maintenance_logs", {"equipment": "motor"})     # no LLM: not limited
        return first, second, logs

    (first, second, logs), errors, _ = _session(env, tmp, body, monkeypatch)
    assert errors == []
    assert not first.is_error
    assert second.is_error and "limit" in second.content[0].text.lower()
    assert not logs.is_error
