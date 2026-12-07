"""🛠️ Troubleshoot tab: the v2 LangGraph agent in the Streamlit app.

The pure helpers at the top (state handling, timeline items, usage summary, work-order card pieces) have
no Streamlit calls and are unit-tested in tests/test_ui_troubleshoot.py. `render()` draws the tab.
The agent never confirms anything: the Confirm / Reject buttons here are the human decision.
"""
from __future__ import annotations

import html
import json
from collections.abc import Callable, Iterator, MutableMapping
from typing import Any

from forgemind.tools.context import ToolError
from forgemind.tools.work_orders import DRAFT_BANNER, LOCKOUT, validate_decision

KEY = "ts"                      # all tab state lives under st.session_state["ts"]
TOOL_LABELS = {"search_manuals": "Search manuals", "lookup_maintenance_logs": "Look up maintenance logs",
               "detect_defect": "Detect surface defect", "draft_work_order": "Draft work order",
               "get_work_order": "Get work order", "answer_from_manuals": "Answer from manuals"}
BADGE_COLOURS = {"draft": "#b26a00", "confirmed": "#1b7a3a", "rejected": "#b00020"}


# ============================================================== session state
def state(ss: MutableMapping) -> dict:
    """The tab's own state: the current session view, a decision error, a run counter."""
    if KEY not in ss:
        ss[KEY] = {"view": None, "error": None, "sessions": 0}
    return ss[KEY]


def reset(ss: MutableMapping) -> None:
    st_ = state(ss)
    st_.update(view=None, error=None)


def apply_view(ss: MutableMapping, view: dict | None) -> None:
    st_ = state(ss)
    st_["view"], st_["error"] = view, None


def turns_left(ss: MutableMapping, public: bool, cap: int) -> int | None:
    """Per-browser-session cap of the public demo, shared with the Ask tab ('asked'). None = no cap."""
    if not public:
        return None
    return max(cap - int(ss.get("asked", 0)), 0)


def take_turn(ss: MutableMapping, public: bool, cap: int) -> bool:
    """Count one user turn that may call the LLM (start or reply). False when the demo cap is used up."""
    left = turns_left(ss, public, cap)
    if left is not None and left <= 0:
        return False
    ss["asked"] = int(ss.get("asked", 0)) + 1
    return True


def phase(view: dict | None) -> str:
    """idle | clarify | decide | done | limited | blocked: what the tab should ask the user next."""
    if not view:
        return "idle"
    return {"awaiting_clarification": "clarify", "awaiting_decision": "decide", "limited": "limited",
            "blocked": "blocked"}.get(view.get("status"), "done")


def decision_error(approve: bool, name: str | None, reason: str | None) -> str | None:
    """Same rule as the store (confirm needs a name, reject needs a reason), checked before the call."""
    try:
        validate_decision(approve, name, reason)
    except ToolError as exc:
        return str(exc)
    return None


# ============================================================== timeline
def format_args(args: dict | None, width: int = 90) -> str:
    parts = []
    for k, v in (args or {}).items():
        if v in (None, [], ""):
            continue
        text = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else repr(v)
        parts.append(f"{k}={text}")
    out = ", ".join(parts)
    return out if len(out) <= width else out[: width - 1] + "…"


def _tool_item(t: dict) -> dict:
    name = t.get("tool", "?")
    detail = format_args(t.get("args"))
    result = t.get("summary") or ("ok" if t.get("ok") else "")
    if not t.get("ok"):
        result = f"error: {t.get('error') or 'failed'}"
    return {"kind": "tool" if t.get("ok") else "error", "icon": "🔧" if t.get("ok") else "⚠️",
            "title": TOOL_LABELS.get(name, name), "code": name, "detail": detail,
            "result": f"{result} · {t.get('ms', 0):.0f} ms"}


def timeline_items(view: dict | None) -> list[dict]:
    """Ordered steps of a session: understanding -> (question / answer)* interleaved with tool calls ->
    draft work order -> fallback / decision. Each item: kind, icon, title, detail, result."""
    if not view:
        return []
    items = []
    understanding = f"Problem: {view.get('problem') or ''}".strip()
    lang = view.get("language")
    extra = f"Language: {lang}" if lang else ""
    if view.get("translated_problem"):
        extra += f" · searched in English: {view['translated_problem']}"
    items.append({"kind": "understand", "icon": "🧠", "title": "Understanding the problem",
                  "detail": understanding, "result": extra})
    qa = view.get("clarifications") or []
    trace = view.get("tool_trace") or []
    for k in range(len(qa) + 1):
        items += [_tool_item(t) for t in trace if int(t.get("after_q", 0)) == k]
        if k < len(qa):
            items.append({"kind": "question", "icon": "❓", "title": "Clarifying question",
                          "detail": qa[k]["question"], "result": f"Answer: {qa[k]['answer']}"})
    items += [_tool_item(t) for t in trace if int(t.get("after_q", 0)) > len(qa)]
    if view.get("status") == "awaiting_clarification":
        items.append({"kind": "question", "icon": "❓", "title": "Clarifying question",
                      "detail": view.get("question") or "", "result": "Waiting for your answer…"})
    wo = view.get("work_order")
    if wo:
        items.append({"kind": "draft", "icon": "📝", "title": f"Draft work order {wo['id']}",
                      "detail": f"{wo['equipment']} · priority {wo['priority']}",
                      "result": "Waiting for a human decision" if wo["status"] == "draft"
                      else f"{wo['status']} by {wo.get('confirmed_by') or 'not given'}"})
    if view.get("fallback"):
        items.append({"kind": "fallback", "icon": "↩️", "title": "Fell back to the plain answer pipeline",
                      "detail": view.get("stop_reason") or "", "result": ""})
    elif view.get("status") == "done" and not wo:
        items.append({"kind": "answer", "icon": "✅", "title": "Answer",
                      "detail": view.get("stop_reason") or "", "result": ""})
    return items


TIMELINE_CSS = """<style>
.fm-tl{position:relative;margin:4px 0 8px 14px;padding-left:26px;border-left:2px solid #c9ced6}
.fm-tl-item{position:relative;margin:0 0 14px 0}
.fm-tl-dot{position:absolute;left:-42px;top:-3px;width:30px;height:30px;border-radius:50%;background:#f4f6f9;
  border:2px solid #c9ced6;text-align:center;line-height:26px;font-size:16px}
.fm-tl-tool .fm-tl-dot,.fm-tl-draft .fm-tl-dot{border-color:#4a78c2}
.fm-tl-question .fm-tl-dot{border-color:#b26a00}
.fm-tl-error .fm-tl-dot,.fm-tl-fallback .fm-tl-dot{border-color:#b00020}
.fm-tl-title{font-weight:600}
.fm-tl-detail{font-size:0.9em;color:#444;overflow-wrap:anywhere}
.fm-tl-detail code{font-size:0.85em}
.fm-tl-result{font-size:0.85em;color:#666;overflow-wrap:anywhere}
.fm-tl-error .fm-tl-title,.fm-tl-fallback .fm-tl-title{color:#b00020}
.fm-badge{display:inline-block;padding:2px 10px;border-radius:12px;color:#fff;font-weight:700;
  font-size:0.8em;letter-spacing:0.05em;vertical-align:middle}
.fm-lockout{background:#b00020;color:#fff;padding:10px 14px;border-radius:6px;font-weight:700;margin:6px 0}
</style>"""


def timeline_html(items: list[dict]) -> str:
    e = html.escape
    rows = []
    for it in items:
        code = f" <code>{e(it['code'])}</code>" if it.get("code") else ""
        detail = f'<div class="fm-tl-detail">{e(it["detail"])}</div>' if it.get("detail") else ""
        result = f'<div class="fm-tl-result">{e(it["result"])}</div>' if it.get("result") else ""
        rows.append(f'<div class="fm-tl-item fm-tl-{e(it["kind"])}"><div class="fm-tl-dot">{e(it["icon"])}</div>'
                    f'<div class="fm-tl-title">{e(it["title"])}{code}</div>{detail}{result}</div>')
    return f'<div class="fm-tl">{"".join(rows)}</div>'


def event_line(ev: dict) -> str | None:
    """One live progress line for a streamed graph event (markdown), or None to skip it."""
    node = ev.get("node")
    if node == "intake":
        if ev.get("blocked"):
            return "🛑 Request blocked by the input guardrail"
        return "🧠 Understanding the problem" + (f" (language: {ev['language']})" if ev.get("language") else "")
    if node == "agent":
        calls = ev.get("calls") or []
        if ev.get("route") == "fallback":
            return f"↩️ Stopping the agent: {ev.get('stop_reason')}"
        if calls and calls[0] == "ask_user":
            return "❓ The agent needs one more detail"
        if calls:
            return f"🤔 Planning: call `{calls[0]}`"
        return "✍️ Writing the answer"
    if node == "tools":
        t = ev.get("trace")
        if not t:
            return f"↩️ {ev.get('stop_reason')}" if ev.get("stop_reason") else None
        it = _tool_item(t)
        return f"{it['icon']} {it['title']} ({it['detail'] or 'no arguments'}) → {it['result']}"
    if node == "clarify":
        return "💬 Got your answer, continuing" if ev.get("question") else None
    if node == "finalize":
        return f"✅ Done: {ev.get('stop_reason')}"
    if node == "fallback":
        return f"↩️ Used the plain answer pipeline: {ev.get('stop_reason')}"
    return None


# ============================================================== cost / latency
def compact(n: int) -> str:
    """1234 -> '1.2k', 20000 -> '20k' (keeps the metric tiles from truncating)."""
    if n < 1000:
        return str(n)
    k = n / 1000
    return f"{k:.0f}k" if k >= 10 or k == int(k) else f"{k:.1f}k"


def usage_summary(view: dict | None) -> list[tuple[str, str, str]]:
    """(label, value, help) for the per-session metrics row."""
    if not view:
        return []
    u, lim = view.get("usage") or {}, view.get("limits") or {}
    tokens = int(u.get("prompt_tokens", 0)) + int(u.get("completion_tokens", 0))

    def of(key):
        return f"{int(u.get(key, 0))} / {lim[key]}" if key in lim else str(int(u.get(key, 0)))
    return [
        ("LLM calls", of("llm_calls"), "Agent turns plus LLM calls inside tools (e.g. translation), vs the limit"),
        ("Tool calls", of("tool_calls"), "Tools run in this session, vs the limit"),
        ("Searches", of("searches"), "Manual searches, vs the limit"),
        ("Tokens", compact(tokens),
         f"Prompt + completion tokens of the agent: {tokens:,}"
         + (f" of the {lim['tokens']:,} budget" if "tokens" in lim else "")),
        ("Agent time", f"{float(view.get('elapsed_ms') or 0) / 1000:.1f} s",
         "Working time of the agent; time spent waiting for you is not counted"),
    ]


# ============================================================== work-order card pieces
def evidence_by_chunk(view: dict | None) -> dict[str, dict]:
    return {e["chunk_id"]: e for e in (view or {}).get("evidence") or []}


def numbered(chunk_ids: list[str], ev: dict[str, dict]) -> str:
    """'[1][3]' for the chunk ids that have an evidence number in this session."""
    ns = sorted({ev[c]["n"] for c in chunk_ids if c in ev})
    return "".join(f"[{n}]" for n in ns)


def cause_lines(wo: dict, ev: dict[str, dict]) -> list[str]:
    return [f"{c['cause']} {numbered([r['chunk_id'] for r in c.get('citations', [])], ev)}".strip()
            for c in wo.get("likely_causes") or []]


def card_sources(wo: dict, ev: dict[str, dict]) -> list[dict]:
    """Evidence cited anywhere on the card (causes + work-order citations), in [n] order."""
    ids = [r["chunk_id"] for c in wo.get("likely_causes") or [] for r in c.get("citations", [])]
    ids += [r["chunk_id"] for r in wo.get("citations") or []]
    seen = {}
    for cid in ids:
        if cid in ev:
            seen[cid] = ev[cid]
        elif cid not in seen:
            cite = next((r["citation"] for r in wo.get("citations") or [] if r["chunk_id"] == cid), cid)
            seen[cid] = {"n": None, "chunk_id": cid, "citation": cite, "text": "", "score": None}
    return sorted(seen.values(), key=lambda s: (s["n"] is None, s["n"] or 0))


def lockout_needed(wo: dict) -> bool:
    return bool(wo.get("lockout_required")) or any(LOCKOUT.search(s) for s in wo.get("safety_steps") or [])


def badge_html(status: str) -> str:
    colour = BADGE_COLOURS.get(status, "#555")
    return f'<span class="fm-badge" style="background:{colour}">{html.escape(status.upper())}</span>'


def confidence_text(conf: float | None, threshold: float | None) -> str:
    if conf is None:
        return "n/a"
    if threshold is not None and conf < threshold:
        return f"{conf:.3f} (low)"
    return f"{conf:.3f}"


def priority_text(priority: str) -> str:
    return {"critical": "🔴 critical", "high": "🟠 high", "medium": "🟡 medium", "low": "🟢 low"}.get(
        priority, priority)


# ============================================================== Streamlit rendering
def _run_live(st, events: Iterator[dict], label: str) -> dict | None:
    """Consume a stream of graph events, showing each step as it happens; returns the final view."""
    view = None
    with st.status(label, expanded=True) as box:
        for ev in events:
            if ev.get("node") == "done":
                view = ev["view"]
                continue
            line = event_line(ev)
            if line:
                st.markdown(line)
        box.update(label="Agent finished this turn", state="complete", expanded=False)
    return view


def _list(st, title: str, items: list[str], ordered: bool = True, empty: str = "none") -> None:
    st.markdown(f"**{title}**")
    if not items:
        st.caption(empty)
        return
    st.markdown("\n".join(f"{i}. {s}" if ordered else f"- {s}" for i, s in enumerate(items, start=1)))


def _card(st, view: dict, threshold: float | None) -> None:
    wo, ev = view["work_order"], evidence_by_chunk(view)
    with st.container(border=True):
        st.markdown(f"#### Work order `{html.escape(wo['id'])}` &nbsp; {badge_html(wo['status'])}",
                    unsafe_allow_html=True)
        if wo["status"] == "draft":
            st.caption(DRAFT_BANNER)
        if lockout_needed(wo):
            st.markdown('<div class="fm-lockout">⚠ LOCKOUT / ISOLATION REQUIRED before any work on this '
                        'equipment</div>', unsafe_allow_html=True)
        c = st.columns(3)
        c[0].markdown(f"**Equipment**  \n{wo['equipment']}" + (f" · {wo['area']}" if wo.get("area") else ""))
        c[1].markdown(f"**Priority**  \n{priority_text(wo['priority'])}")
        c[2].markdown(f"**Confidence**  \n{confidence_text(wo.get('confidence'), threshold)}",
                      help="Best rerank score of this session's manual searches")
        st.markdown(f"**Symptom**  \n{wo['symptom']}")
        _list(st, "Likely causes", cause_lines(wo, ev), ordered=False, empty="none cited")
        sources = card_sources(wo, ev)
        if sources:
            with st.expander(f"Sources ({len(sources)})"):
                for s in sources:
                    n = f"[{s['n']}] " if s.get("n") else ""
                    st.markdown(f"**{n}{s['citation']}**")
                    if s.get("text"):
                        st.caption(s["text"][:600])
        _list(st, "Safety steps", wo.get("safety_steps") or [], empty="none in the cited material")
        _list(st, "Steps", wo.get("steps") or [])
        _list(st, "Parts / tools", wo.get("parts") or [], ordered=False)
        _list(st, "Open questions", wo.get("open_questions") or [], ordered=False)
        if wo["status"] != "draft":
            who = wo.get("confirmed_by") or "not given"
            st.markdown(f"**Decision:** {wo['status']} by {who} at {wo.get('confirmed_at') or ''}"
                        + (f"  \n**Reason:** {wo['decision_reason']}" if wo.get("decision_reason") else ""))


def _decision(st, agent, ss, view: dict) -> None:
    st.markdown("##### Human decision")
    st.caption("The agent cannot approve its own work order. Confirm with your name, or reject with a reason.")
    left, right = st.columns(2)
    sid = view["session_id"]
    with left.form(f"ts_confirm_{sid}", border=True):
        name = st.text_input("Your name (confirmed by)", max_chars=80, key=f"ts_name_{sid}")
        confirm = st.form_submit_button("✅ Confirm work order", type="primary")
    with right.form(f"ts_reject_{sid}", border=True):
        reason = st.text_input("Reason for rejecting", max_chars=300, key=f"ts_reason_{sid}")
        reject = st.form_submit_button("❌ Reject work order")
    if confirm or reject:
        approve = bool(confirm)
        err = decision_error(approve, name if approve else None, None if approve else reason)
        if err:
            state(ss)["error"] = err
        else:
            try:
                apply_view(ss, agent.decide(sid, approve, name if approve else None, None if approve else reason))
            except Exception as exc:          # stale session / already decided: show, keep the page usable
                state(ss)["error"] = str(exc)
        st.rerun()


def _downloads(st, agent, view: dict) -> None:
    from forgemind.tools.work_orders import export_json, export_pdf
    wo = agent.store.get(view["work_order"]["id"])
    if wo is None:
        return
    with st.container(horizontal=True, wrap=True):          # wraps on narrow screens instead of truncating
        st.download_button("⬇ Download JSON", export_json(wo), file_name=f"{wo.id}.json", mime="application/json")
        st.download_button("⬇ Download PDF", export_pdf(wo), file_name=f"{wo.id}.pdf", mime="application/pdf")


def render(fm, get_agent: Callable[[], Any], public: bool) -> None:
    import streamlit as st
    ss = st.session_state
    tab = state(ss)
    cap = fm.s.demo_max_questions_per_session
    st.markdown(TIMELINE_CSS, unsafe_allow_html=True)
    st.caption("Describe a fault. The agent searches the manuals and maintenance logs, asks if something is "
               "unclear, and drafts a work order that a person must confirm or reject.")
    view = tab["view"]
    current = phase(view)

    if current in ("idle", "done", "limited", "blocked"):
        with st.form("ts_start", clear_on_submit=False, border=True):
            problem = st.text_area("Problem", max_chars=1000, height=90,
                                   placeholder="e.g. Cooling water pump is making a crackling noise and the "
                                               "discharge pressure is low. Please draft a work order.")
            c = st.columns([1, 1, 3])
            go = c[0].form_submit_button("🛠️ Troubleshoot", type="primary")
            new = c[1].form_submit_button("New session") if view else False
        if new:
            reset(ss)
            st.rerun()
        if go:
            if not (problem or "").strip():
                st.warning("Describe the problem first.")
            elif not take_turn(ss, public, cap):
                st.warning(f"This demo allows {cap} questions per session. Thanks for trying ForgeMind!")
            else:
                tab["sessions"] += 1
                apply_view(ss, _run_live(st, get_agent().stream_start(problem.strip()), "Agent working…"))
                st.rerun()

    if not view:
        return
    if view.get("status") == "limited":
        st.warning(view.get("answer") or "The demo limit is reached.")
        return
    if view.get("fallback"):
        st.warning(f"↩️ The agent stopped ({view.get('stop_reason')}) and the plain answer pipeline answered "
                   "instead. No work order was drafted by the fallback.", icon="⚠️")

    st.markdown("##### Agent steps")
    st.markdown(timeline_html(timeline_items(view)), unsafe_allow_html=True)

    if current == "clarify":
        with st.form(f"ts_reply_{view['session_id']}_{len(view.get('clarifications') or [])}", border=True):
            st.markdown(f"**❓ {view.get('question')}**")
            text = st.text_input("Your answer", max_chars=500)
            send = st.form_submit_button("Send answer", type="primary")
        if send:
            if not (text or "").strip():
                st.warning("Type an answer first.")
            elif not take_turn(ss, public, cap):
                st.warning(f"This demo allows {cap} questions per session. Thanks for trying ForgeMind!")
            else:
                try:
                    apply_view(ss, _run_live(st, get_agent().stream_reply(view["session_id"], text.strip()),
                                             "Agent continuing…"))
                except Exception as exc:
                    tab["error"] = str(exc)
                st.rerun()

    if view.get("answer") and current != "clarify":
        st.markdown("##### Answer")
        st.markdown(view["answer"])
        if view.get("citations"):
            with st.expander(f"Answer sources ({len(view['citations'])})"):
                for c in view["citations"]:
                    st.markdown(f"**[{c['n']}] {c['citation']}**")
                    st.caption((c.get("text") or "")[:600])

    for w in view.get("warnings") or []:
        st.caption(f"⚠ {w}")

    if view.get("work_order"):
        _card(st, view, getattr(fm, "min_relevance", None))
        if view["work_order"]["status"] == "draft" and current == "decide":
            _decision(st, get_agent(), ss, view)
        elif view["work_order"]["status"] != "draft":
            _downloads(st, get_agent(), view)
    if tab.get("error"):
        st.error(tab["error"])

    st.markdown("##### Session cost and latency")
    with st.container(horizontal=True, wrap=True, gap="medium"):   # tiles wrap instead of truncating
        for label, value, helptext in usage_summary(view):
            st.metric(label, value, help=helptext, width=150, border=True)
