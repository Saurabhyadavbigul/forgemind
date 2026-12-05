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
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from forgemind.agent.defect_tool import open_image
from forgemind.agent.pipeline import ForgeMind
from forgemind.retrieval.retriever import MODES
from forgemind.retrieval.vector_store import describe

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
MAX_IMAGE_BYTES = 5 * 1024 * 1024
state: dict[str, ForgeMind] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["fm"] = ForgeMind.from_settings()      # load models and index once, not per request
    yield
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
