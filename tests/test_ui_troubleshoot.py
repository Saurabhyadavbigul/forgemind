"""Troubleshoot tab (v2 step 5): pure helpers, plus a Streamlit AppTest smoke test of the whole tab with the
scripted fake agent LLM (FM_AGENT_FAKE_LLM=1, no network)."""
import json

import pytest

from forgemind.agent_graph.fake_llm import QUESTION
from ui import troubleshoot as ts

TRACE = [{"tool": "search_manuals", "args": {"query": "pump noise", "k": 5}, "ok": True, "error": None,
          "summary": "5 passages", "ms": 12.3, "after_q": 1},
         {"tool": "lookup_maintenance_logs", "args": {"equipment": "pump"}, "ok": False,
          "error": "no log file", "summary": "", "ms": 1.0, "after_q": 1},
         {"tool": "draft_work_order", "args": {"equipment": "pump"}, "ok": True, "error": None,
          "summary": "draft WO-20261207-abcdef", "ms": 4.0, "after_q": 1}]
WO = {"id": "WO-20261207-abcdef", "status": "draft", "equipment": "pump", "area": None, "priority": "high",
      "symptom": "crackling noise", "lockout_required": False, "safety_steps": ["Isolate the motor supply"],
      "steps": ["Clean the strainer"], "parts": [], "open_questions": ["Is the valve open?"],
      "confidence": 0.42, "citations": [{"chunk_id": "c1", "citation": "Pump manual p.3"},
                                        {"chunk_id": "c9", "citation": "Old SOP p.1"}],
      "likely_causes": [{"cause": "Blocked strainer", "citations": [{"chunk_id": "c2", "citation": "SOP p.2"},
                                                                     {"chunk_id": "c1", "citation": "x"}]}]}
VIEW = {"session_id": "s1", "status": "awaiting_decision", "problem": "Pump noise <b>loud</b>", "language": "en",
        "translated_problem": None, "question": None, "clarifications": [{"question": "Which pump?",
                                                                          "answer": "Cooling water"}],
        "tool_trace": TRACE, "work_order": WO, "fallback": False, "stop_reason": "awaiting_decision",
        "usage": {"llm_calls": 4, "tool_calls": 3, "searches": 1, "clarifications": 1, "prompt_tokens": 900,
                  "completion_tokens": 100},
        "limits": {"llm_calls": 5, "tool_calls": 4, "searches": 2, "clarifications": 2, "tokens": 20000},
        "elapsed_ms": 1534.0,
        "evidence": [{"n": 1, "chunk_id": "c1", "citation": "Pump manual p.3", "text": "t1", "score": 0.4},
                     {"n": 2, "chunk_id": "c2", "citation": "SOP p.2", "text": "t2", "score": 0.3}]}


# --------------------------------------------------------------------------- state handling
def test_state_reset_apply_and_phase():
    ss = {}
    tab = ts.state(ss)
    assert tab == {"view": None, "error": None, "sessions": 0} and ts.state(ss) is tab
    assert ts.phase(None) == "idle"
    tab["error"] = "old"
    ts.apply_view(ss, VIEW)
    assert ts.state(ss)["view"] is VIEW and ts.state(ss)["error"] is None
    assert ts.phase(VIEW) == "decide"
    assert ts.phase({**VIEW, "status": "awaiting_clarification"}) == "clarify"
    assert ts.phase({**VIEW, "status": "done"}) == "done" and ts.phase({"status": "limited"}) == "limited"
    ts.reset(ss)
    assert ts.state(ss)["view"] is None


def test_turn_cap_is_shared_with_the_ask_tab_on_a_public_demo():
    ss = {"asked": 1}
    assert ts.turns_left(ss, public=False, cap=2) is None and ts.take_turn(ss, False, 2)   # no cap locally
    ss = {"asked": 1}
    assert ts.turns_left(ss, True, 2) == 1
    assert ts.take_turn(ss, True, 2) and ss["asked"] == 2
    assert not ts.take_turn(ss, True, 2) and ss["asked"] == 2
    assert ts.turns_left(ss, True, 2) == 0


def test_decision_rules_match_the_store():
    assert ts.decision_error(True, "Shift engineer A", None) is None
    assert "confirmed_by" in ts.decision_error(True, "  ", None)
    assert "reason" in ts.decision_error(False, None, "")
    assert ts.decision_error(False, None, "Wrong pump") is None
    assert "80" in ts.decision_error(True, "x" * 81, None)


# --------------------------------------------------------------------------- timeline
def test_timeline_orders_understanding_question_tools_draft():
    items = ts.timeline_items(VIEW)
    assert [i["kind"] for i in items] == ["understand", "question", "tool", "error", "tool", "draft"]
    assert items[1]["detail"] == "Which pump?" and items[1]["result"] == "Answer: Cooling water"
    assert items[2]["code"] == "search_manuals" and "query='pump noise'" in items[2]["detail"]
    assert items[2]["result"].startswith("5 passages")
    assert items[3]["result"] == "error: no log file · 1 ms"
    assert items[-1]["result"] == "Waiting for a human decision"


def test_timeline_pending_question_fallback_and_answer():
    waiting = {**VIEW, "status": "awaiting_clarification", "question": "Since when?", "work_order": None,
               "tool_trace": [], "clarifications": []}
    items = ts.timeline_items(waiting)
    assert items[-1]["kind"] == "question" and items[-1]["result"].startswith("Waiting")
    fb = ts.timeline_items({**VIEW, "status": "done", "work_order": None, "fallback": True,
                            "stop_reason": "fallback (limit: 5 LLM calls)"})
    assert fb[-1]["kind"] == "fallback" and "limit" in fb[-1]["detail"]
    done = ts.timeline_items({**VIEW, "status": "done", "work_order": None, "stop_reason": "answered"})
    assert done[-1]["kind"] == "answer"
    assert ts.timeline_items(None) == []


def test_timeline_html_escapes_user_text():
    out = ts.timeline_html(ts.timeline_items(VIEW))
    assert "<b>loud</b>" not in out and "&lt;b&gt;loud&lt;/b&gt;" in out
    assert out.count('class="fm-tl-item') == 6 and "fm-tl-error" in out


def test_format_args_and_event_lines():
    assert ts.format_args({"query": "x", "k": 5, "area": None}) == "query='x', k=5"
    assert ts.format_args({"query": "y" * 200}).endswith("…")
    assert ts.event_line({"node": "agent", "calls": ["ask_user"], "route": "clarify"}).startswith("❓")
    assert "search_manuals" in ts.event_line({"node": "agent", "calls": ["search_manuals"], "route": "tools"})
    assert ts.event_line({"node": "agent", "calls": [], "route": "finalize"}).startswith("✍️")
    assert "5 passages" in ts.event_line({"node": "tools", "trace": TRACE[0]})
    assert "limit" in ts.event_line({"node": "agent", "route": "fallback", "stop_reason": "limit: 5 LLM calls"})
    assert ts.event_line({"node": "session"}) is None


# --------------------------------------------------------------------------- cost / card helpers
def test_usage_summary_shows_used_vs_limit():
    rows = dict((label, value) for label, value, _ in ts.usage_summary(VIEW))
    assert rows == {"LLM calls": "4 / 5", "Tool calls": "3 / 4", "Searches": "1 / 2", "Tokens": "1k",
                    "Agent time": "1.5 s"}
    assert "20,000" in dict((label, h) for label, _, h in ts.usage_summary(VIEW))["Tokens"]
    assert ts.usage_summary(None) == []
    assert [ts.compact(n) for n in (999, 1000, 5892, 20000, 123456)] == ["999", "1k", "5.9k", "20k", "123k"]


def test_card_helpers():
    ev = ts.evidence_by_chunk(VIEW)
    assert ts.cause_lines(WO, ev) == ["Blocked strainer [1][2]"]
    srcs = ts.card_sources(WO, ev)
    assert [s["n"] for s in srcs] == [1, 2, None] and srcs[-1]["citation"] == "Old SOP p.1"
    assert ts.lockout_needed(WO)                                 # "Isolate" in a safety step
    assert not ts.lockout_needed({**WO, "safety_steps": ["Wear gloves"]})
    assert ts.lockout_needed({**WO, "safety_steps": [], "lockout_required": True})
    assert "DRAFT" in ts.badge_html("draft") and "#b00020" in ts.badge_html("rejected")
    assert ts.confidence_text(0.001, 0.01) == "0.001 (low)" and ts.confidence_text(None, 0.1) == "n/a"
    assert ts.priority_text("high") == "🟠 high"


# --------------------------------------------------------------------------- AppTest smoke (fake LLM)
@pytest.fixture()
def app(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    import streamlit as st
    from forgemind.config import ROOT, get_settings
    for key, val in {"FM_AGENT_FAKE_LLM": "1", "FM_DOCS_DIR": str(ROOT / "data" / "sample_docs"),
                     "FM_INDEX_DIR": str(tmp_path / "index"), "FM_METRICS_DB": str(tmp_path / "m.sqlite"),
                     "FM_WORK_ORDERS_DB": str(tmp_path / "wo.sqlite"),
                     "FM_AGENT_DB": str(tmp_path / "agent.sqlite")}.items():
        monkeypatch.setenv(key, val)
    get_settings.cache_clear()
    st.cache_resource.clear()
    at = AppTest.from_file(str(ROOT / "ui" / "app.py"), default_timeout=180)
    yield at
    st.cache_resource.clear()
    get_settings.cache_clear()


def _button(at, label):
    return next(b for b in at.button if b.label == label)


def test_apptest_full_troubleshoot_session(app):
    at = app.run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["💬 Ask", "📊 Live metrics", "🧪 Evaluation", "🛠️ Troubleshoot"]
    problem = next(t for t in at.text_area if t.label == "Problem")
    problem.input("Cooling water pump makes a crackling noise and the discharge pressure is low")
    _button(at, "🛠️ Troubleshoot").click()
    at.run()
    assert not at.exception
    view = at.session_state["ts"]["view"]
    assert view["status"] == "awaiting_clarification" and view["question"] == QUESTION
    answer = next(t for t in at.text_input if t.label == "Your answer")
    answer.input("Cooling water pump in the hot strip mill, since yesterday")
    _button(at, "Send answer").click()
    at.run()
    assert not at.exception
    view = at.session_state["ts"]["view"]
    assert view["status"] == "awaiting_decision" and view["work_order"]["status"] == "draft"
    md = " ".join(m.value for m in at.markdown)
    assert "DRAFT" in md and "Likely causes" in md and "Open questions" in md and "Agent steps" in md
    assert "LOCKOUT / ISOLATION REQUIRED" in md                  # the fake draft cites the LOTO procedure
    assert [m.label for m in at.metric][-5:] == ["LLM calls", "Tool calls", "Searches", "Tokens", "Agent time"]

    _button(at, "✅ Confirm work order").click()                 # no name: refused, still a draft
    at.run()
    assert at.session_state["ts"]["view"]["work_order"]["status"] == "draft"
    assert any("confirmed_by" in e.value for e in at.error)
    next(t for t in at.text_input if t.label.startswith("Your name")).input("Shift engineer A")
    _button(at, "✅ Confirm work order").click()
    at.run()
    assert not at.exception
    wo = at.session_state["ts"]["view"]["work_order"]
    assert wo["status"] == "confirmed" and wo["confirmed_by"] == "Shift engineer A"
    assert not at.error
    labels = [b.label for b in at.get("download_button")]
    assert labels == ["⬇ Download JSON", "⬇ Download PDF"]
    json.dumps(wo)                                                # the view stays JSON-able


def test_apptest_fallback_banner_when_the_agent_hits_a_limit(app, monkeypatch):
    monkeypatch.setenv("FM_AGENT_MAX_LLM_CALLS", "2")          # question + one search, then the limit
    from forgemind.config import get_settings
    get_settings.cache_clear()
    at = app.run()
    next(t for t in at.text_area if t.label == "Problem").input("Cooling water pump makes a crackling noise")
    _button(at, "🛠️ Troubleshoot").click()
    at.run()
    next(t for t in at.text_input if t.label == "Your answer").input("Cooling water pump, since yesterday")
    _button(at, "Send answer").click()
    at.run()
    assert not at.exception
    view = at.session_state["ts"]["view"]
    assert view["fallback"] and view["status"] == "done" and "limit" in view["stop_reason"]
    assert any("plain answer pipeline" in w.value for w in at.warning)
    assert not view["work_order"] and not [b for b in at.button if "Confirm" in b.label]
