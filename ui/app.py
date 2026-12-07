"""ForgeMind Streamlit app: chat, live metrics dashboard, evaluation report and the troubleshooting agent.

Run:  streamlit run ui/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgemind.agent.defect_tool import NEU_LABELS  # noqa: E402
from forgemind.agent.pipeline import ForgeMind       # noqa: E402
from ui.troubleshoot import render as render_troubleshoot  # noqa: E402

st.set_page_config(page_title="ForgeMind", page_icon="⚙️", layout="wide")


@st.cache_resource(show_spinner="Loading models and index...")
def get_engine() -> ForgeMind:
    return ForgeMind.from_settings()


@st.cache_resource(show_spinner="Starting the troubleshooting agent...")
def get_agent():
    from forgemind.agent_graph import AgentService
    return AgentService(get_engine())


fm = get_engine()

with st.sidebar:
    st.title("ForgeMind")
    st.caption("AI maintenance copilot for steel plants")
    st.markdown(
        f"- Chunks indexed: **{len(fm.retriever.kb.chunks)}**\n"
        f"- Embedder: `{fm.embedder.name}`\n"
        f"- Reranker: `{getattr(fm.retriever.reranker, 'name', 'none')}`\n"
        f"- LLM: `{fm.llm.provider}`\n"
        f"- Defect model: {'loaded' if fm.detector and fm.detector.available else 'not loaded (pick type manually)'}"
    )
    PUBLIC = fm.s.public_demo
    if PUBLIC:
        # public demo: always the evaluated production mode with abstain, cache on, usage capped
        mode, use_cache = "hybrid_rerank", True
        st.caption(f"Public demo: production mode (hybrid + rerank + abstain), "
                   f"{fm.s.demo_max_questions_per_session} questions per session.")
    else:
        mode = st.selectbox("Retrieval mode", ["hybrid_rerank", "hybrid", "dense", "sparse"],
                            help="Switch modes to see the ablation live")
        use_cache = st.toggle("Answer cache", value=True)
    if st.button("Clear chat"):
        st.session_state.history = []
        st.session_state.last = None

chat_tab, dash_tab, eval_tab, trouble_tab = st.tabs(["💬 Ask", "📊 Live metrics", "🧪 Evaluation",
                                                     "🛠️ Troubleshoot"])

# ============================================================== chat
with chat_tab:
    st.session_state.setdefault("history", [])
    with st.expander("📷 Analyse a steel surface image", expanded=False):
        img_file = st.file_uploader("Defect image", type=["jpg", "jpeg", "png", "bmp"])
        manual = None
        if not (fm.detector and fm.detector.available):
            manual = st.selectbox("Defect type (model not loaded)", ["-"] + NEU_LABELS)
            manual = None if manual == "-" else manual
        run_image = st.button("Analyse defect", disabled=img_file is None and manual is None)

    for turn in st.session_state.history:
        with st.chat_message("user"):
            st.write(turn["q"])
        with st.chat_message("assistant"):
            st.markdown(turn["a"])

    question = st.chat_input("Describe the problem, e.g. 'Conveyor motor is overheating'")
    st.session_state.setdefault("asked", 0)
    if (question or run_image) and PUBLIC and st.session_state.asked >= fm.s.demo_max_questions_per_session:
        st.warning(f"This demo allows {fm.s.demo_max_questions_per_session} questions per session. "
                   "Thanks for trying ForgeMind!")
        question, run_image = None, False
    if question or run_image:
        st.session_state.asked += 1
        q = question or ""
        image_bytes = img_file.getvalue() if (run_image and img_file) else None
        with st.chat_message("user"):
            st.write(q or "Analyse the uploaded defect")
            if image_bytes:
                st.image(image_bytes, width=220)
        with st.chat_message("assistant"):
            status = st.empty()
            box = st.empty()
            text, done = "", None
            for ev in fm.stream(q, image=image_bytes, defect_label=manual if run_image else None,
                                mode=mode, use_cache=use_cache):
                if ev["type"] == "defect":
                    d = ev["defect"]
                    status.info(f"Defect: **{d['label']}** ({d['source']}, confidence {d['confidence']})")
                elif ev["type"] == "route":
                    status.caption(f"Routed to **{ev['tier']}** model: {ev['reason']}")
                elif ev["type"] == "token":
                    text += ev["text"]
                    box.markdown(text + "▌")
                elif ev["type"] == "done":
                    done = ev
            ans = done["answer"]
            box.markdown(ans.text)
            lat = ans.latency_ms
            cols = st.columns(4)
            cols[0].metric("Route", ans.route)
            cols[1].metric("Latency", f"{lat.get('total', 0):.0f} ms")
            cols[2].metric("Tokens", ans.usage.prompt_tokens + ans.usage.completion_tokens)
            cols[3].metric("Cost", f"${ans.usage.cost_usd:.5f}")
            stages = [f"{k.replace('_', ' ')} {v:.0f} ms" for k, v in lat.items() if k != "total"]
            if stages:
                st.caption(" · ".join(stages))
            if ans.translated_query:
                st.caption(f"Searched the manuals in English: _{ans.translated_query}_")
            if ans.citations:
                with st.expander(f"Sources ({len(ans.citations)})"):
                    for c in ans.citations:
                        st.markdown(f"**[{c['n']}] {c['citation']}** · score {c['score']}")
                        st.caption(c["text"][:600])
        st.session_state.history.append({"q": q or "(image)", "a": ans.text})
        # remember the last answer so the feedback buttons survive Streamlit's rerun on click
        st.session_state.last = {"request_id": done.get("request_id"), "answer": ans.text, "feedback": None}

    # feedback lives outside the "new question" block: clicking a button reruns the
    # script with no new question, and the click must still be handled
    last = st.session_state.get("last")
    if last and last["request_id"] and fm.tracker is not None:
        if last["feedback"] is None:
            st.caption("Was this answer useful?")
            f1, f2, _ = st.columns([1, 1, 8])
            if f1.button("👍", key=f"up{last['request_id']}"):
                fm.tracker.feedback(last["request_id"], True)
                last["feedback"] = "up"
                st.rerun()
            if f2.button("👎", key=f"down{last['request_id']}"):
                fm.tracker.feedback(last["request_id"], False)
                last["feedback"] = "down"
                st.rerun()
        else:
            st.caption("Thanks for the feedback " + ("👍" if last["feedback"] == "up" else "👎"))

# ============================================================== dashboard
with dash_tab:
    if fm.tracker is None:
        st.info("Tracking disabled.")
    else:
        df = fm.tracker.frame()
        if df.empty:
            st.info("Ask a few questions to see live metrics.")
        else:
            s = fm.tracker.summary()
            k = st.columns(5)
            k[0].metric("Requests", s["requests"])
            k[1].metric("p95 latency", f"{s['p95_ms']:.0f} ms", help=f"p50 {s['p50_ms']:.0f} ms")
            k[2].metric("Cache hit rate", f"{s['cache_hit_rate']:.0%}")
            k[3].metric("Small-model share", f"{s['small_model_share']:.0%}")
            k[4].metric("Total cost", f"${s['total_cost_usd']:.4f}")
            df["time"] = pd.to_datetime(df.ts, unit="s")
            c1, c2 = st.columns(2)
            c1.plotly_chart(px.line(df, x="time", y="total_ms", markers=True,
                                    title="Latency per request (ms)"), width="stretch")
            c2.plotly_chart(px.histogram(df, x="route", title="Requests by route"), width="stretch")
            stages = pd.DataFrame([json.loads(x) for x in df.stages]).drop(
                columns=["total", "time_to_first_token"], errors="ignore").select_dtypes("number")
            stage_avg = stages.mean().sort_values().rename_axis("stage").reset_index(name="ms")
            c3, c4 = st.columns(2)
            c3.plotly_chart(px.bar(stage_avg, x="ms", y="stage", orientation="h",
                                   title="Average time per stage (ms)"), width="stretch")
            c4.plotly_chart(px.line(df, x="time", y=df.cost_usd.cumsum(), title="Cumulative cost (USD)"),
                            width="stretch")
            if not PUBLIC:       # the per-request table shows question text: never on a public demo
                st.dataframe(df[["time", "query", "route", "model", "cache_hit", "total_ms", "cost_usd",
                                 "confidence", "feedback"]].iloc[::-1], width="stretch", hide_index=True)

# ============================================================== evaluation
with eval_tab:
    report_path = ROOT / "eval" / "reports" / "latest.json"
    if not report_path.exists():
        st.info("Run `python eval/run_eval.py` to generate the evaluation report.")
    else:
        r = json.loads(report_path.read_text(encoding="utf-8"))
        st.caption(f"Run {r['run_at']} · {r['embedder']} · {r['reranker']} · {r['llm']}")
        st.subheader("Retrieval ablation")
        abl = pd.DataFrame(r["retrieval"])
        st.dataframe(abl, width="stretch", hide_index=True)
        metric_col = [c for c in abl.columns if c.startswith("hit@")][0]
        st.plotly_chart(px.bar(abl, x="mode", y=[metric_col, "mrr"], barmode="group",
                               title="Retrieval quality by mode"), width="stretch")
        if r.get("end_to_end"):
            st.subheader("End-to-end")
            st.json(r["end_to_end"])
        if r.get("cache"):
            st.subheader("Answer cache (repeat traffic)")
            st.json(r["cache"])

# ============================================================== troubleshooting agent (v2)
with trouble_tab:
    render_troubleshoot(fm, get_agent, PUBLIC)
