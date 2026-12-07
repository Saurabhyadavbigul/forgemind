"""FastAPI service.

Run:  uvicorn forgemind.api.main:app --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from forgemind.agent.defect_tool import open_image
from forgemind.agent.pipeline import ForgeMind
from forgemind.agent_graph import AgentService, LimitReached, SessionConflict, SessionNotFound
from forgemind.tools import ToolError, export_json, export_pdf
from forgemind.retrieval.retriever import MODES
from forgemind.retrieval.vector_store import describe

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
MAX_IMAGE_BYTES = 5 * 1024 * 1024
state: dict[str, ForgeMind] = {}


def build_agent(fm: ForgeMind) -> AgentService:
    return AgentService(fm)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["fm"] = ForgeMind.from_settings()      # load models and index once, not per request
    state["agent"] = build_agent(state["fm"])
    yield
    state["agent"].close()
    state.clear()


app = FastAPI(title="ForgeMind API", version="1.0.0", lifespan=lifespan)


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    mode: str = "hybrid_rerank"
    use_cache: bool = True
    defect_label: str | None = None


class FeedbackRequest(BaseModel):
    request_id: str
    positive: bool


def _fm() -> ForgeMind:
    return state["fm"]


def _serialise(ev: dict) -> dict:
    if ev["type"] == "done":
        return {**ev, "answer": asdict(ev["answer"])}
    return ev


@app.get("/health")
def health() -> dict:
    fm = _fm()
    kb = fm.retriever.kb
    return {"status": "ok", "chunks": len(kb.chunks), "docs_dir": kb.params.get("docs_dir"),
            "skipped_documents": len(kb.skipped), "embedder": fm.embedder.name,
            "vector_store": describe(fm.retriever.store),
            "reranker": getattr(fm.retriever.reranker, "name", None), "min_relevance": fm.min_relevance,
            "llm": fm.llm.provider, "public_demo": fm.s.public_demo,
            "defect_model": bool(fm.detector and fm.detector.available)}


def _check_mode(mode: str) -> None:
    if mode not in MODES:
        raise HTTPException(422, f"mode must be one of {MODES}")


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    _check_mode(req.mode)
    done = None
    for ev in _fm().stream(req.query, defect_label=req.defect_label, mode=req.mode, use_cache=req.use_cache):
        if ev["type"] == "done":
            done = _serialise(ev)
    return done


@app.post("/ask/stream")
def ask_stream(req: AskRequest) -> StreamingResponse:
    """Server-Sent Events: route, language, sources, token..., done."""
    _check_mode(req.mode)      # validate before the 200 response starts streaming

    def gen():
        for ev in _fm().stream(req.query, defect_label=req.defect_label, mode=req.mode, use_cache=req.use_cache):
            yield f"data: {json.dumps(_serialise(ev), default=str)}\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")


def _run_image(data: bytes, query: str, defect_label: str | None) -> dict:
    done = None
    for ev in _fm().stream(query, image=data, defect_label=defect_label):
        if ev["type"] == "done":
            done = _serialise(ev)
    return done


@app.post("/ask/image")
async def ask_image(file: UploadFile = File(...), query: str = Form(""), defect_label: str | None = Form(None)) -> dict:
    data = await file.read(MAX_IMAGE_BYTES + 1)          # never read more than the limit into memory
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "image larger than 5 MB")
    try:
        open_image(data)                                    # header check: type, emptiness, pixel count
    except ValueError as exc:
        raise HTTPException(400, f"not a usable image: {exc}") from exc
    # the pipeline is blocking (model inference, LLM call): run it off the event loop
    return await run_in_threadpool(_run_image, data, query, defect_label)


@app.post("/feedback")
def feedback(req: FeedbackRequest) -> dict:
    fm = _fm()
    if not fm.tracker or not fm.tracker.feedback(req.request_id, req.positive):
        raise HTTPException(404, "unknown request_id")
    return {"ok": True}


@app.get("/metrics")
def metrics() -> dict:
    fm = _fm()
    summary = fm.tracker.summary() if fm.tracker else {}
    if fm.cache is not None:
        summary["cache_entries"] = len(fm.cache)
    return summary


# --------------------------------------------------------------------------- v2 agent
class AgentStart(BaseModel):
    problem: str = Field(..., min_length=1, max_length=1000)
    image_b64: str | None = Field(None, max_length=7_000_000)        # ~5 MB image
    defect_label: str | None = Field(None, max_length=40)


class AgentReply(BaseModel):
    text: str = Field(..., min_length=1, max_length=500)


class AgentDecision(BaseModel):
    approve: bool
    confirmed_by: str | None = Field(None, max_length=80, description="Required to confirm")
    reason: str | None = Field(None, max_length=300, description="Required to reject")


def _agent() -> AgentService:
    return state["agent"]


def _agent_call(fn, *args):
    try:
        return fn(*args)
    except SessionNotFound as exc:
        raise HTTPException(404, f"unknown session or no work order: {exc}") from exc
    except SessionConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except LimitReached as exc:
        raise HTTPException(429, str(exc)) from exc
    except ToolError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/agent/start")
def agent_start(req: AgentStart) -> dict:
    """Start a troubleshooting session. status: awaiting_clarification | awaiting_decision | done | blocked
    | limited. A drafted work order waits for POST /agent/{id}/decide (a human); the agent cannot approve it."""
    return _agent_call(_agent().start, req.problem, req.image_b64, req.defect_label)


@app.post("/agent/{session_id}/reply")
def agent_reply(session_id: str, req: AgentReply) -> dict:
    return _agent_call(_agent().reply, session_id, req.text)


@app.get("/agent/{session_id}")
def agent_get(session_id: str) -> dict:
    return _agent_call(_agent().get, session_id)


@app.post("/agent/{session_id}/decide")
def agent_decide(session_id: str, req: AgentDecision) -> dict:
    return _agent_call(_agent().decide, session_id, req.approve, req.confirmed_by, req.reason)


@app.get("/agent/{session_id}/work_order.json")
def agent_work_order_json(session_id: str) -> Response:
    wo = _agent_call(_agent().work_order, session_id)
    return Response(export_json(wo), media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="{wo.id}.json"'})


@app.get("/agent/{session_id}/work_order.pdf")
def agent_work_order_pdf(session_id: str) -> Response:
    wo = _agent_call(_agent().work_order, session_id)
    return Response(export_pdf(wo), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{wo.id}.pdf"'})
