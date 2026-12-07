"""Session API over the agent graph, used by FastAPI (and later the UI / MCP).

Sessions are LangGraph threads. Checkpoints go to SQLite (FM_AGENT_DB) so a clarifying question can be
answered in a later request or after a restart. On a public demo they stay in memory instead, so no
question text is written to disk (same privacy rule as the hashed query log).
"""
from __future__ import annotations

import logging
import sqlite3
import threading
import uuid
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from forgemind.agent.pipeline import LIMIT_TEXT
from forgemind.agent_graph.graph import AgentRuntime, Limits, build_graph
from forgemind.tools import WorkOrderStore
from forgemind.tools.schemas import WorkOrder
from forgemind.tools.work_orders import validate_decision

log = logging.getLogger(__name__)


class SessionNotFound(KeyError):
    pass


class SessionConflict(RuntimeError):
    """The session is not waiting for this kind of input (e.g. a reply when no question is open)."""


class LimitReached(RuntimeError):
    pass


class AgentService:
    def __init__(self, fm, db_path: Path | None = None, store: WorkOrderStore | None = None, llm=None,
                 model: str | None = None, limits: Limits | None = None, in_memory: bool | None = None):
        s = fm.s
        self.fm = fm
        self.store = store or WorkOrderStore(s.work_orders_db)
        self.in_memory = s.public_demo if in_memory is None else in_memory
        self._con = None
        if self.in_memory:
            saver = InMemorySaver()
        else:
            from langgraph.checkpoint.sqlite import SqliteSaver
            path = Path(db_path or s.agent_db)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._con = sqlite3.connect(str(path), check_same_thread=False)
            saver = SqliteSaver(self._con)
        if llm is None and s.agent_fake_llm:
            from forgemind.agent_graph.fake_llm import FakeAgentLLM
            llm, model = FakeAgentLLM(), model or FakeAgentLLM.MODEL
        self.runtime = AgentRuntime(fm, self.store, llm=llm, model=model, limits=limits)
        self.graph = build_graph(self.runtime, saver)
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._guard = threading.Lock()

    def close(self) -> None:
        if self._con is not None:
            self._con.close()
            self._con = None

    # ------------------------------------------------------------ helpers
    def _lock(self, sid: str) -> threading.Lock:
        with self._guard:
            return self._locks[sid]

    @staticmethod
    def _cfg(sid: str) -> dict:
        return {"configurable": {"thread_id": sid}}

    def _take_budget(self) -> None:
        """Same daily cap as /ask on a public demo: one unit per user turn that may call the LLM."""
        limiter = self.fm.limiter
        if limiter is not None and not limiter.try_acquire():
            raise LimitReached(LIMIT_TEXT)

    def _snapshot(self, sid: str):
        snap = self.graph.get_state(self._cfg(sid))
        if not snap.values:
            raise SessionNotFound(sid)
        return snap

    def _interrupt(self, snap) -> dict | None:
        return snap.interrupts[0].value if snap.interrupts else None

    # ------------------------------------------------------------ public API
    def start(self, problem: str, image_b64: str | None = None, defect_label: str | None = None) -> dict:
        return _last_view(self.stream_start(problem, image_b64, defect_label))

    def reply(self, sid: str, text: str) -> dict:
        return _last_view(self.stream_reply(sid, text))

    def stream_start(self, problem: str, image_b64: str | None = None, defect_label: str | None = None
                     ) -> Iterator[dict]:
        """Like start(), but yields one event per graph step (for a live timeline); the last event is
        {"node": "done", "view": <session view>}."""
        try:
            self._take_budget()
        except LimitReached:
            yield {"node": "done", "view": {
                "session_id": None, "status": "limited", "answer": LIMIT_TEXT, "question": None, "citations": [],
                "tool_trace": [], "work_order": None, "warnings": [], "dropped": [], "language": None,
                "translated_problem": None, "stop_reason": "limited", "fallback": False, "usage": {},
                "limits": self.limits(), "clarifications": [], "elapsed_ms": 0.0, "problem": problem,
                "evidence": []}}
            return
        sid = uuid.uuid4().hex
        with self._lock(sid):
            yield {"node": "session", "session_id": sid}
            yield from self._run(sid, {"session_id": sid, "problem": problem, "image_b64": image_b64,
                                       "defect_label": defect_label})
            yield {"node": "done", "view": self._view(sid)}

    def stream_reply(self, sid: str, text: str) -> Iterator[dict]:
        with self._lock(sid):
            pending = self._interrupt(self._snapshot(sid))
            if not pending or pending.get("kind") != "clarify":
                raise SessionConflict("this session is not waiting for a reply")
            self._take_budget()
            yield from self._run(sid, Command(resume=text))
            yield {"node": "done", "view": self._view(sid)}

    def _run(self, sid: str, inp) -> Iterator[dict]:
        for chunk in self.graph.stream(inp, self._cfg(sid), stream_mode="updates"):
            for node, update in chunk.items():
                if isinstance(update, dict):
                    yield {"node": node, **_event(node, update)}

    def decide(self, sid: str, approve: bool, confirmed_by: str | None = None, reason: str | None = None) -> dict:
        """The human step: a confirm needs a name, a reject needs a reason. Validated before resuming,
        so a bad request leaves the session waiting."""
        name, why = validate_decision(approve, confirmed_by, reason)
        with self._lock(sid):
            pending = self._interrupt(self._snapshot(sid))
            if not pending or pending.get("kind") != "decision":
                raise SessionConflict("this session has no work order waiting for a decision")
            wo = self.store.get(pending["work_order_id"])
            if wo is None or wo.status != "draft":
                raise SessionConflict(f"work order {pending['work_order_id']} is not a draft")
            self.graph.invoke(Command(resume={"approve": bool(approve), "confirmed_by": name, "reason": why}),
                              self._cfg(sid))
            return self._view(sid)

    def limits(self) -> dict:
        lim = self.runtime.limits
        return {"llm_calls": lim.llm_calls, "tool_calls": lim.tool_calls, "searches": lim.searches,
                "clarifications": lim.clarifications, "tokens": lim.tokens}

    def get(self, sid: str) -> dict:
        with self._lock(sid):
            return self._view(sid)

    def work_order(self, sid: str) -> WorkOrder:
        values = self._snapshot(sid).values
        wo_id = (values.get("work_order") or {}).get("id")
        wo = self.store.get(wo_id) if wo_id else None
        if wo is None:
            raise SessionNotFound(f"session {sid} has no work order")
        return wo

    # ------------------------------------------------------------ view
    def _view(self, sid: str) -> dict:
        snap = self._snapshot(sid)
        v, pending = snap.values, self._interrupt(snap)
        if pending and pending.get("kind") == "clarify":
            status = "awaiting_clarification"
        elif pending and pending.get("kind") == "decision":
            status = "awaiting_decision"
        elif v.get("stop_reason") == "blocked":
            status = "blocked"
        else:
            status = "done"
        wo = v.get("work_order")
        if wo:                                       # the store is the source of truth for the status
            current = self.store.get(wo["id"])
            wo = current.model_dump(mode="json") if current else wo
        waiting = status == "awaiting_clarification"
        return {
            "session_id": sid, "status": status,
            "question": pending.get("question") if waiting else None,
            "answer": None if waiting else v.get("answer"),
            "citations": [] if waiting else [{k: c.get(k) for k in ("n", "chunk_id", "citation", "text", "score")}
                                             for c in v.get("citations") or []],
            "tool_trace": v.get("tool_trace") or [], "work_order": wo, "warnings": v.get("warnings") or [],
            "dropped": v.get("dropped") or [], "language": v.get("language"),
            "translated_problem": v.get("english"), "stop_reason": v.get("stop_reason"),
            "fallback": bool(v.get("fallback")),
            "usage": {k: v.get(k, 0) for k in ("llm_calls", "tool_calls", "searches", "clarifications",
                                               "prompt_tokens", "completion_tokens")},
            "limits": self.limits(), "elapsed_ms": v.get("elapsed_ms", 0.0), "problem": v.get("problem"),
            "evidence": sorted(({k: e.get(k) for k in ("n", "chunk_id", "citation", "text", "score")}
                                for e in (v.get("evidence") or {}).values()), key=lambda e: e["n"]),
            "clarifications": [{"question": q, "answer": a} for q, a in
                               zip(v.get("questions") or [], v.get("replies") or [])],
        }


def _last_view(events: Iterator[dict]) -> dict:
    view = None
    for ev in events:
        if ev["node"] == "done":
            view = ev["view"]
    return view


def _event(node: str, update: dict) -> dict:
    """A small, display-ready summary of one graph step (no raw evidence text)."""
    if node == "intake":
        return {"language": update.get("language"), "translated": update.get("english"),
                "blocked": update.get("stop_reason") == "blocked"}
    if node == "agent":
        return {"route": update.get("route"), "calls": [p["name"] for p in update.get("pending") or []],
                "stop_reason": update.get("stop_reason")}
    if node == "tools":
        trace = update.get("tool_trace") or []
        return {"trace": trace[-1] if trace else None, "stop_reason": update.get("stop_reason")}
    if node == "clarify":
        return {"question": (update.get("questions") or [None])[-1]}
    if node in ("finalize", "fallback", "await_decision"):
        return {"stop_reason": update.get("stop_reason")}
    return {}
