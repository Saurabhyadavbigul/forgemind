"""LangGraph troubleshooting agent (v2 step 4).

    START -> intake -> agent <-> tools            (one tool call per LLM turn)
                         |  <-> clarify            (interrupt: at most N clarifying questions)
                         +-> finalize -> await_decision (interrupt: human approves / rejects the draft)
                         +-> fallback (v1 /ask pipeline) on an error or an exceeded limit

Guarantees enforced in code:
  * per-session limits: LLM calls (agent turns + LLM calls inside tools), tool calls, searches,
    clarifying questions and tokens; exceeding one falls back to the v1 answer pipeline;
  * the final answer keeps only lines / sentences that cite evidence returned by tools in this session;
  * a work order is only ever a draft here: no tool confirms it; the graph stops in `await_decision`
    and only `decide` (API / UI, a human) resumes it.
State is plain JSON-able data so the SQLite checkpointer can persist it between HTTP requests.
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from forgemind.agent.guardrails import ABSTAIN_TEXT, check_input, looks_like_injection, normalise_citations
from forgemind.agent.language import detect_language
from forgemind.agent_graph.prompts import ASK_USER_TOOL, agent_system, problem_message
from forgemind.config import Settings
from forgemind.llm.client import LLMError
from forgemind.schemas import Usage
from forgemind.tools import AGENT_TOOLS, ToolContext, WorkOrderStore, openai_tools, run_tool
from forgemind.tools.schemas import Passage

log = logging.getLogger(__name__)
MAX_TOOL_TEXT = 700          # characters of each passage sent back to the model (token budget)


class AgentState(TypedDict, total=False):
    session_id: str
    problem: str
    image_b64: str | None
    defect_label: str | None
    language: str
    english: str | None
    defect: dict | None
    messages: list[dict]
    pending: list[dict]                  # tool calls of the last assistant turn
    evidence: dict[str, dict]            # chunk_id -> Passage dict
    tool_trace: list[dict]
    questions: list[str]                 # clarifying questions asked (same order as replies)
    replies: list[str]                   # answers to clarifying questions
    work_order: dict | None
    warnings: list[str]
    answer: str | None
    citations: list[dict]
    dropped: list[str]                   # uncited lines removed from the answer
    route: str
    stop_reason: str | None
    fallback: bool
    decision: dict | None
    llm_calls: int
    tool_calls: int
    searches: int
    clarifications: int
    best_confidence: float | None        # best rerank confidence over this session's searches
    log_hits: int                        # maintenance-log rows returned
    prompt_tokens: int
    completion_tokens: int
    elapsed_ms: float                    # agent working time (waiting for the human is not counted)


@dataclass
class Limits:
    llm_calls: int = 5
    tool_calls: int = 4
    searches: int = 2
    clarifications: int = 2
    tokens: int = 20000

    @classmethod
    def from_settings(cls, s: Settings) -> "Limits":
        return cls(s.agent_max_llm_calls, s.agent_max_tool_calls, s.agent_max_searches,
                   s.agent_max_clarifications, s.agent_max_tokens)


# --------------------------------------------------------------------------- answer check
_LIST_ITEM = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_CITE = re.compile(r"\[(\d+)\]")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_HEADING = re.compile(r"^(?:#{1,4}\s.*|\*\*[^*\[\]]+\*\*:?|[^\[\]]+:)$")


def keep_cited(text: str, valid: set[int]) -> tuple[str, list[int], list[str]]:
    """Drop citations to unknown evidence, then every list item / sentence without a citation.
    Short connective lines ("Likely causes:") stay. Returns (text, cited numbers, dropped lines)."""
    text = normalise_citations(text or "").strip()
    if text.startswith(ABSTAIN_TEXT[:30]):
        return ABSTAIN_TEXT, [], []
    cited: list[int] = []
    kept: list[str] = []
    dropped: list[str] = []

    def clean(s: str) -> tuple[str, list[int]]:
        ns = [int(n) for n in _CITE.findall(s) if int(n) in valid]
        return _CITE.sub(lambda m: m.group(0) if int(m.group(1)) in valid else "", s).rstrip(), ns

    for line in text.splitlines():
        if not line.strip():
            kept.append("")
            continue
        if not _LIST_ITEM.match(line) and not _CITE.search(line) and len(line.split()) <= 12 \
                and _HEADING.match(line.strip()):
            kept.append(line.rstrip())   # "Likely causes:" / "**Checks**" connect the cited items
            continue
        if _LIST_ITEM.match(line) or len(line.split()) <= 6:
            s, ns = clean(line)
            if ns:
                kept.append(s)
                cited += ns
            else:
                dropped.append(line.strip())
            continue
        good = []
        for sent in _SENTENCE.split(line):
            s, ns = clean(sent)
            if ns:
                good.append(s)
                cited += ns
            elif sent.strip():
                dropped.append(sent.strip())
        if good:
            kept.append(" ".join(good))
    body = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    if not cited:
        return ABSTAIN_TEXT, [], dropped
    return body, list(dict.fromkeys(cited)), dropped


# --------------------------------------------------------------------------- graph
class AgentRuntime:
    """Everything the nodes need that is not state: engine, agent LLM, store, limits."""

    def __init__(self, fm, store: WorkOrderStore, llm=None, model: str | None = None, limits: Limits | None = None):
        self.fm, self.store = fm, store
        self.llm = llm if llm is not None else fm.llm
        self.model = model or fm.s.agent_model or fm.model_for("small")
        self.limits = limits or Limits.from_settings(fm.s)

    def ctx(self, state: AgentState) -> ToolContext:
        return ToolContext(self.fm, self.store, request_id=state["session_id"], language=state.get("language", "en"),
                           evidence={k: Passage(**v) for k, v in (state.get("evidence") or {}).items()},
                           best_confidence=state.get("best_confidence"))


def _add_usage(state: AgentState, usages: list[Usage]) -> dict:
    return {"llm_calls": state.get("llm_calls", 0) + len(usages),
            "prompt_tokens": state.get("prompt_tokens", 0) + sum(u.prompt_tokens for u in usages),
            "completion_tokens": state.get("completion_tokens", 0) + sum(u.completion_tokens for u in usages)}


def _tool_message(call_id: str, result: dict) -> dict:
    out = result.get("output")
    if out and "passages" in out:              # keep the model's context small
        out = {**out, "passages": [{**p, "text": p["text"][:MAX_TOOL_TEXT]} for p in out["passages"]]}
    payload = {"ok": result["ok"], "output": out, "error": result.get("error")}
    return {"role": "tool", "tool_call_id": call_id, "content": json.dumps(payload, ensure_ascii=False)}


def _error_message(call_id: str, error: str) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": json.dumps({"ok": False, "error": error})}


def build_graph(rt: AgentRuntime, checkpointer):
    lim = rt.limits

    # ---------------------------------------------------------------- intake
    def intake(state: AgentState) -> dict:
        problem = (state.get("problem") or "").strip()
        check = check_input(problem)
        if not check.ok:
            return {"route": "end", "stop_reason": "blocked", "answer": f"Request blocked: {check.reason}.",
                    "citations": [], "messages": []}
        update: dict = {"language": detect_language(problem), "english": None, "defect": None, "evidence": {},
                        "tool_trace": [], "questions": [], "replies": [], "warnings": [], "dropped": [], "work_order": None,
                        "fallback": False, "llm_calls": 0, "tool_calls": 0, "searches": 0, "clarifications": 0,
                        "best_confidence": None, "log_hits": 0,
                        "prompt_tokens": 0, "completion_tokens": 0}
        if update["language"] != "en" and rt.fm.translator is not None:
            english, usage = rt.fm.translator.translate(problem)
            update["english"] = english
            if usage is not None:
                update.update(_add_usage(update, [usage]))
        if state.get("image_b64") or state.get("defect_label"):
            ctx = rt.ctx({**state, **update})
            res = run_tool("detect_defect", ctx, {"image_b64": state.get("image_b64"),
                                                  "defect_label": state.get("defect_label")}).to_dict()
            update["tool_trace"] = [_trace(res, {"defect_label": state.get("defect_label"),
                                                 "image": bool(state.get("image_b64"))})]
            update["tool_calls"] = 1
            if res["ok"]:
                update["defect"] = res["output"]
            else:
                update["warnings"] = [f"defect tool: {res['error']}"]
        update["messages"] = [{"role": "system", "content": agent_system(lim.searches)},
                              {"role": "user", "content": problem_message(problem, update["english"],
                                                                          update["defect"])}]
        update["route"] = "agent"
        return update

    # ---------------------------------------------------------------- agent (one LLM turn)
    def agent(state: AgentState) -> dict:
        used_tokens = state.get("prompt_tokens", 0) + state.get("completion_tokens", 0)
        if state.get("llm_calls", 0) >= lim.llm_calls:
            return {"route": "fallback", "stop_reason": f"limit: {lim.llm_calls} LLM calls"}
        if used_tokens >= lim.tokens:
            return {"route": "fallback", "stop_reason": f"limit: token budget {lim.tokens}"}
        tools = openai_tools(AGENT_TOOLS) + ([ASK_USER_TOOL] if state.get("clarifications", 0) < lim.clarifications
                                             else [])
        try:
            turn = rt.llm.chat(state["messages"], rt.model, tools=tools)
        except LLMError as exc:
            log.warning("agent LLM call failed: %s", exc)
            return {"route": "fallback", "stop_reason": f"error: {str(exc)[:200]}"}
        update = _add_usage(state, [turn.usage])
        update["messages"] = state["messages"] + [turn.message()]
        if turn.tool_calls:
            update["pending"] = [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in turn.tool_calls]
            update["route"] = "clarify" if turn.tool_calls[0].name == "ask_user" else "tools"
        else:
            update["pending"], update["route"] = [], "finalize"
            update["answer"] = turn.content
        return update

    # ---------------------------------------------------------------- tools (exactly one call)
    def tools(state: AgentState) -> dict:
        first, rest = state["pending"][0], state["pending"][1:]
        if state.get("tool_calls", 0) >= lim.tool_calls:
            return {"route": "fallback", "stop_reason": f"limit: {lim.tool_calls} tool calls"}
        ctx = rt.ctx(state)
        update: dict = {"searches": state.get("searches", 0), "warnings": list(state.get("warnings") or [])}
        if first["name"] == "search_manuals" and update["searches"] >= lim.searches:
            res = {"name": first["name"], "ok": False, "output": None, "ms": 0.0,
                   "error": f"search limit reached ({lim.searches}); answer from the evidence you already have"}
        else:
            res = run_tool(first["name"], ctx, first["arguments"]).to_dict()
            if first["name"] == "search_manuals":
                update["searches"] += 1
        if res["ok"] and first["name"] == "search_manuals" and res["output"]["confidence"] is not None:
            update["best_confidence"] = max(state.get("best_confidence") or 0.0, res["output"]["confidence"])
        if res["ok"] and first["name"] == "lookup_maintenance_logs" and res["output"]["records"]:
            update["log_hits"] = state.get("log_hits", 0) + len(res["output"]["records"])
        if res["ok"] and first["name"] == "draft_work_order":
            update["work_order"] = res["output"]["work_order"]
            update["warnings"] += res["output"].get("warnings", [])
        messages = state["messages"] + [_tool_message(first["id"], res)]
        messages += [_error_message(c["id"], "only one tool call at a time: call it again if it is still needed")
                     for c in rest]
        update.update(_add_usage(state, ctx.llm_usage))
        update.update(messages=messages, pending=[], route="agent", tool_calls=state.get("tool_calls", 0) + 1,
                      evidence={k: v.model_dump() for k, v in ctx.evidence.items()},
                      tool_trace=list(state.get("tool_trace") or [])
                      + [{**_trace(res, _args(first["arguments"])), "after_q": state.get("clarifications", 0)}])
        return update

    # ---------------------------------------------------------------- clarify (interrupt)
    def clarify(state: AgentState) -> dict:
        first, rest = state["pending"][0], state["pending"][1:]
        args = _args(first["arguments"])
        question = str(args.get("question") or "").strip()[:300]
        if state.get("clarifications", 0) >= lim.clarifications or not question:
            error = "no more clarifying questions: use the tools" if question else "ask_user needs a question"
            return {"messages": state["messages"] + [_error_message(first["id"], error)]
                    + [_error_message(c["id"], "one tool call at a time") for c in rest], "pending": [],
                    "route": "agent"}
        reply = interrupt({"kind": "clarify", "question": question})
        reply = str(reply or "").strip()[:500]
        if looks_like_injection(reply):
            reply = "(reply removed by the injection filter)"
        messages = state["messages"] + [{"role": "tool", "tool_call_id": first["id"],
                                         "content": json.dumps({"ok": True, "output": {"answer": reply}},
                                                               ensure_ascii=False)}]
        messages += [_error_message(c["id"], "one tool call at a time") for c in rest]
        return {"messages": messages, "pending": [], "route": "agent",
                "clarifications": state.get("clarifications", 0) + 1,
                "questions": list(state.get("questions") or []) + [question],
                "replies": list(state.get("replies") or []) + [reply]}

    # ---------------------------------------------------------------- finalize
    def finalize(state: AgentState) -> dict:
        evidence = state.get("evidence") or {}
        by_n = {v["n"]: v for v in evidence.values()}
        text, cited, dropped = keep_cited(state.get("answer") or "", set(by_n))
        # same abstain rule as v1: if every search scored below the calibrated threshold and no log row
        # matched, the manuals do not cover the problem, whatever the model wrote
        best = state.get("best_confidence")
        if (best is not None and best < rt.fm.min_relevance and not state.get("log_hits")
                and not state.get("work_order") and text != ABSTAIN_TEXT):
            dropped = dropped + [text]
            text, cited = ABSTAIN_TEXT, []
        stop = "awaiting_decision" if state.get("work_order") else (
            "abstained" if text == ABSTAIN_TEXT else "answered")
        return {"answer": text, "citations": [by_n[n] for n in cited], "dropped": dropped, "stop_reason": stop,
                "route": "decide" if state.get("work_order") else "end"}

    # ---------------------------------------------------------------- fallback to v1
    def fallback(state: AgentState) -> dict:
        question = " ".join([state.get("problem") or ""] + list(state.get("replies") or [])).strip()
        try:
            ans = rt.fm.ask(question[:1000], use_cache=True)
            text, cites = ans.text, [{"n": c["n"], "chunk_id": c["chunk_id"], "citation": c["citation"],
                                      "text": c.get("text", ""), "score": c.get("score", 0.0)}
                                     for c in ans.citations]
        except Exception as exc:          # the last resort must not fail
            log.exception("v1 fallback failed")
            text, cites = f"The assistant is unavailable right now ({type(exc).__name__}).", []
        reason = state.get("stop_reason") or "fallback"
        return {"answer": text, "citations": cites, "fallback": True, "stop_reason": f"fallback ({reason})",
                "route": "decide" if state.get("work_order") else "end"}

    # ---------------------------------------------------------------- human decision (interrupt)
    def await_decision(state: AgentState) -> dict:
        wo = state["work_order"]
        decision = interrupt({"kind": "decision", "work_order_id": wo["id"]})
        decided = rt.store.decide(wo["id"], bool(decision["approve"]), decision.get("confirmed_by"),
                                  decision.get("reason"))
        return {"work_order": decided.model_dump(mode="json"), "decision": decision,
                "stop_reason": f"work order {decided.status}"}

    g = StateGraph(AgentState)
    for name, fn in [("intake", intake), ("agent", agent), ("tools", tools), ("clarify", clarify),
                     ("finalize", finalize), ("fallback", fallback), ("await_decision", await_decision)]:
        g.add_node(name, _timed(fn))
    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", _router, {"agent": "agent", "end": END})
    g.add_conditional_edges("agent", _router, {"tools": "tools", "clarify": "clarify", "finalize": "finalize",
                                               "fallback": "fallback"})
    g.add_conditional_edges("tools", _router, {"agent": "agent", "fallback": "fallback"})
    g.add_edge("clarify", "agent")
    g.add_conditional_edges("finalize", _router, {"decide": "await_decision", "end": END})
    g.add_conditional_edges("fallback", _router, {"decide": "await_decision", "end": END})
    g.add_edge("await_decision", END)
    return g.compile(checkpointer=checkpointer)


def _timed(fn):
    """Add the node's own run time to state["elapsed_ms"]. A node paused by interrupt() raises before it
    returns, so time spent waiting for the human is never counted."""
    def run(state: AgentState) -> dict:
        t0 = time.perf_counter()
        out = fn(state)
        base = 0.0 if fn.__name__ == "intake" else state.get("elapsed_ms", 0.0)
        return {**out, "elapsed_ms": round(base + (time.perf_counter() - t0) * 1000, 1)}
    run.__name__ = fn.__name__
    return run


def _router(state: AgentState) -> str:
    return state["route"]


def _args(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        val = json.loads(raw or "{}")
        return val if isinstance(val, dict) else {}
    except ValueError:
        return {}


def _trace(res: dict, args: dict) -> dict:
    out = res.get("output") or {}
    summary = (f"{len(out['passages'])} passages" if "passages" in out else
               f"{len(out['records'])} log rows" if "records" in out else
               f"draft {out['work_order']['id']}" if "work_order" in out else
               f"label {out.get('label')}" if "label" in out else "")
    shown = {k: v for k, v in args.items() if k != "image_b64"}
    return {"tool": res["name"], "args": shown, "ok": res["ok"], "error": res.get("error"), "summary": summary,
            "ms": res.get("ms", 0.0)}


Status = Literal["awaiting_clarification", "awaiting_decision", "done", "blocked", "limited"]
