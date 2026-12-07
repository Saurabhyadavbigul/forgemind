"""Scripted stand-in for the agent LLM (FM_AGENT_FAKE_LLM=1).

It walks one complete troubleshooting session so the UI can be checked without any API call:
ask one clarifying question -> search the manuals -> look up the maintenance logs (or, when the first search
found no isolation / lockout step, search once more for it) -> draft a work order (likely causes, safety steps,
open questions, all taken from the returned passages) -> cited answer. That is 5 LLM calls, the default limit.
Everything it writes is copied from tool results, so the normal citation checks apply unchanged.
"""
from __future__ import annotations

import json
import re

from forgemind.llm.client import ChatTurn, OfflineLLM, ToolCall, _content_tokens, estimate_tokens
from forgemind.schemas import Usage

QUESTION = "Which machine is it (equipment name or area), and since when does the problem happen?"
EQUIPMENT_WORDS = ("pump", "motor", "compressor", "fan", "blower", "conveyor", "gearbox", "bearing", "valve",
                   "crane", "mill", "furnace", "roller")
_SENT = re.compile(r"(?<=[.!?])\s+")
_SAFETY = re.compile(r"\b(lock[- ]?out|isolat\w*|tag[- ]?out|de-?energi[sz]\w*|PPE|permit)\b", re.I)
_CAUSE = re.compile(r"\b(cause[sd]?|due to|worn|wear|misalign\w*|loose|unbalance\w*|imbalance|clogg\w*|"
                    r"leak\w*|overload\w*|lubricat\w*|contaminat\w*|damage\w*|fail\w*)\b", re.I)
_REQUEST = re.compile(r"[^.!?]*\b(work order|job card)\b[^.!?]*[.!?]?", re.I)
_LOG_FIELD = re.compile(r"\b(log_id|root_cause|action): ([^;]+)")
_URGENT = re.compile(r"\b(vibrat\w*|overheat\w*|smoke|trip\w*|burn\w*|spark\w*|noise|leak\w*)\b", re.I)


class FakeAgentLLM:
    provider = "fake"
    MODEL = "fake-scripted-agent"

    def chat(self, messages: list[dict], model: str, tools: list[dict] | None = None, max_tokens: int = 800,
             temperature: float = 0.1) -> ChatTurn:
        names = {t["function"]["name"] for t in tools or []}
        results = _tool_results(messages)
        done = {name for name, _ in results}
        problem = _problem(messages)
        replies = [out.get("answer", "") for name, out in results if name == "ask_user" and out]
        searched = [out.get("passages", []) for name, out in results if name == "search_manuals" and out]
        passages = [p for group in searched for p in group] + _log_passages(results)
        first = searched[0] if searched else []
        context = " ".join([_REQUEST.sub(" ", problem), *replies]).strip() or problem
        equipment = _equipment(context)
        searches = sum(1 for name, _ in results if name == "search_manuals")
        has_safety = bool(_sentences(passages, _SAFETY))
        if "ask_user" in names and "ask_user" not in done:
            turn = _call("ask_user", {"question": QUESTION})
        elif "search_manuals" in names and searches == 0:
            turn = _call("search_manuals", {"query": " ".join(context.split())[:500], "k": 5})
        elif "search_manuals" in names and searches == 1 and not has_safety and "draft_work_order" in names:
            turn = _call("search_manuals", {"query": f"lockout isolation before maintenance on the {equipment}",
                                            "k": 3})
        elif ("lookup_maintenance_logs" in names and "lookup_maintenance_logs" not in done and searches == 1
              and "draft_work_order" not in done):
            turn = _call("lookup_maintenance_logs", {"equipment": equipment, "limit": 5})
        elif "draft_work_order" in names and "draft_work_order" not in done and passages:
            turn = _call("draft_work_order", _draft(problem, equipment, replies, passages, first))
        else:
            evidence = [f"[{p['n']}] ({p['citation']})\n{p['text']}" for p in passages]
            turn = ChatTurn(OfflineLLM._answer("Context:\n" + "\n\n".join(evidence) + "\n\nQuestion: " + context))
        turn.usage = Usage(model=self.MODEL, prompt_tokens=_content_tokens(messages),
                           completion_tokens=estimate_tokens(turn.content or json.dumps(turn.message())))
        return turn


def _call(name: str, args: dict) -> ChatTurn:
    return ChatTurn("", [ToolCall(f"fake_{name}", name, json.dumps(args))])


def _problem(messages: list[dict]) -> str:
    for m in messages:
        if m.get("role") == "user":
            text = m.get("content") or ""
            english = re.search(r"English translation[^:]*: (.*)", text)
            first = text.split("\n", 1)[0].removeprefix("Problem: ")
            return (english.group(1) if english else first).strip()
    return ""


def _tool_results(messages: list[dict]) -> list[tuple[str, dict | None]]:
    """(tool name, output) of every tool message, in order; output is None for an error."""
    ids: dict[str, str] = {}
    out: list[tuple[str, dict | None]] = []
    for m in messages:
        for c in m.get("tool_calls") or []:
            ids[c["id"]] = c["function"]["name"]
        if m.get("role") == "tool" and m.get("tool_call_id") in ids:
            try:
                payload = json.loads(m["content"])
            except (ValueError, TypeError):
                payload = {}
            out.append((ids[m["tool_call_id"]], payload.get("output") if payload.get("ok") else None))
    return out


def _log_passages(results: list[tuple[str, dict | None]]) -> list[dict]:
    """Indexed log rows from lookup_maintenance_logs, in the same shape as search passages."""
    out = []
    for name, res in results:
        if name != "lookup_maintenance_logs" or not res:
            continue
        for r in res.get("records", []):
            if r.get("chunk_id") and r.get("n"):
                out.append({"n": r["n"], "chunk_id": r["chunk_id"], "citation": f"Maintenance log {r['log_id']}",
                            "text": f"log_id: {r['log_id']}; symptom: {r['symptom']}; root_cause: {r['root_cause']}; "
                                    f"action: {r['action']}"})
    return out


def _equipment(text: str) -> str:
    low = text.lower()
    for word in EQUIPMENT_WORDS:
        if word in low:
            return word
    return "equipment"


def _sentences(passages: list[dict], pattern: re.Pattern) -> list[tuple[str, str]]:
    found, seen = [], set()
    for p in passages:
        text = p["text"].split("\n", 1)[-1] if p["text"].startswith("[") else p["text"]   # drop chunk header
        body = " ".join(text.split())
        for s in _SENT.split(body):
            s = re.sub(r"#+\s*\S+(\s+\S+){0,4}?\s+(?=[A-Z])", "", s, count=1) if s.startswith("#") else s
            s = re.sub(r"^\d+[.)]\s+", "", s.strip(" -•*"))
            if 15 <= len(s) <= 280 and pattern.search(s) and s.lower() not in seen:
                seen.add(s.lower())
                found.append((s, p["chunk_id"]))
    return found


def _log_fields(p: dict) -> dict[str, str]:
    return {k: v.strip() for k, v in _LOG_FIELD.findall(p["text"])}


def _draft(problem: str, equipment: str, replies: list[str], passages: list[dict], first: list[dict]) -> dict:
    """passages: everything returned so far; first: the passages of the first (problem) search."""
    docs = [p for p in first if "root_cause" not in _log_fields(p)][:3]
    logs = [p for p in passages if "root_cause" in _log_fields(p)][:3]
    safety_hits = _sentences(passages, _SAFETY)[:3]
    safety = [s for s, _ in safety_hits]
    causes = [{"cause": s, "chunk_ids": [cid]} for s, cid in _sentences(docs, _CAUSE) if not _SAFETY.search(s)][:2]
    for p in logs:                                       # past incidents: their recorded root cause
        f = _log_fields(p)
        if not any(f["root_cause"].lower() in c["cause"].lower() for c in causes):
            causes.append({"cause": f"{f['root_cause']} (past incident {f.get('log_id', '?')})"[:300],
                           "chunk_ids": [p["chunk_id"]]})
    steps = [s for s, _ in _sentences(docs, re.compile(r"\w"))
             if s not in safety and s not in {c["cause"] for c in causes}][:4]
    fixes = list(dict.fromkeys(_log_fields(p)["action"] for p in logs if "action" in _log_fields(p)))
    steps += [f"As in past incidents: {a}"[:300] for a in fixes[:2]]
    top = docs + logs
    if not steps:
        steps = [f"Inspect the {equipment} as described in {(top or passages)[0]['citation']}"]
    cited = list(dict.fromkeys([p["chunk_id"] for p in top] + [cid for _, cid in safety_hits]))
    symptom = " / ".join([problem, *replies]) or "reported fault"
    return {
        "equipment": equipment, "symptom": symptom[:300].ljust(3, "."),
        "priority": "high" if _URGENT.search(problem) else "medium",
        "steps": steps, "safety_steps": safety, "parts": [],
        "citation_chunk_ids": cited[:10], "likely_causes": causes[:5],
        "open_questions": ["Is the fault still present after the checks above?",
                           "Which spare parts are in the store for this equipment?"],
    }
