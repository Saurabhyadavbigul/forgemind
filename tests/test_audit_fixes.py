"""Tests for the pre-launch audit fixes (docs/AUDIT.md): privacy, deploy parity, demo limits,
robust ingestion, safe uploads and a non-blocking image endpoint."""
from __future__ import annotations

import io
import json
import socket
import threading
import time
from dataclasses import replace

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from forgemind.agent.defect_tool import DefectResult, open_image
from forgemind.agent.limits import DailyLimiter
from forgemind.config import DEFAULT_MIN_RELEVANCE, Settings
from forgemind.schemas import Answer


def _png(w: int = 64, h: int = 64, mode: str = "RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, (w, h)).save(buf, format="PNG")
    return buf.getvalue()


# ------------------------------------------------------------------ C3 deployed = evaluated
def test_defaults_match_the_evaluated_setup(monkeypatch):
    for key in ("FM_RERANK_MODEL", "FM_RERANK_CANDIDATES", "FM_MIN_RELEVANCE", "FM_SMALL_MODEL", "FM_LARGE_MODEL",
                "FM_LLM_PROVIDER", "FM_SEMANTIC_CACHE", "FM_PUBLIC_DEMO"):
        monkeypatch.delenv(key, raising=False)
    s = Settings()
    assert s.rerank_model == "cross-encoder/ms-marco-MiniLM-L-6-v2" and s.rerank_candidates == 15
    assert s.min_relevance is None and s.min_relevance_for(s.rerank_model) == 0.0025
    assert (s.small_model, s.large_model) == ("openai/gpt-oss-20b", "openai/gpt-oss-120b")
    assert s.llm_provider == "auto" and not s.semantic_cache and not s.public_demo
    # thresholds are per reranker; an explicit FM_MIN_RELEVANCE always wins
    assert s.min_relevance_for("lexical-coverage") == DEFAULT_MIN_RELEVANCE["lexical-coverage"]
    monkeypatch.setenv("FM_MIN_RELEVANCE", "0.3")
    assert Settings().min_relevance_for("anything") == 0.3


def test_docs_dir_prefers_real_manuals_and_falls_back_with_a_warning(monkeypatch, tmp_path, caplog):
    from forgemind import config

    monkeypatch.delenv("FM_DOCS_DIR", raising=False)
    monkeypatch.setattr(config, "ROOT", tmp_path)
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "raw" / ".gitkeep").write_text("")
    with caplog.at_level("WARNING"):
        assert config._default_docs_dir() == tmp_path / "data" / "sample_docs"
    assert "download_manuals.py" in caplog.text
    (tmp_path / "data" / "raw" / "manual.pdf").write_bytes(b"%PDF-1.4")
    assert config._default_docs_dir() == tmp_path / "data" / "raw"
    monkeypatch.setenv("FM_DOCS_DIR", "elsewhere")
    assert config._default_docs_dir() == tmp_path / "elsewhere"


def test_auto_provider_uses_groq_only_with_a_key(monkeypatch):
    from forgemind.llm.client import OfflineLLM, OpenAICompatClient, build_llm

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert isinstance(build_llm("auto"), OfflineLLM)
    monkeypatch.setenv("GROQ_API_KEY", "test-not-a-real-key")
    assert isinstance(build_llm("auto"), OpenAICompatClient)       # no network call on construction


def test_download_manifest_is_official_and_pinned():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "scripts" / "download_manuals.py"
    import sys

    spec = importlib.util.spec_from_file_location("download_manuals", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["download_manuals"] = mod          # dataclasses need the module registered
    spec.loader.exec_module(mod)
    assert len(mod.MANUALS) == 3
    for m in mod.MANUALS:
        assert m.url.startswith("https://www.energy.gov/") and len(m.sha256) == 64 and m.size > 100_000


# ------------------------------------------------------------------ C2 privacy
def test_public_demo_tracker_stores_only_a_hash(tmp_path):
    from forgemind.observability.tracker import Tracker, hash_query

    t = Tracker(tmp_path / "m.sqlite", hash_queries=True)
    t.log(Answer(query="Pump 7 at Plant B is leaking acid", text="x", route="small"), 0.5)
    stored = t.frame().iloc[0]["query"]
    assert stored == hash_query("Pump 7 at Plant B is leaking acid") and "Plant B" not in stored
    t._conn.close()
    assert b"Plant B" not in (tmp_path / "m.sqlite").read_bytes()


# ------------------------------------------------------------------ H1 denial of wallet
def test_daily_limiter_counts_and_resets_next_day():
    now = [0.0]
    lim = DailyLimiter(2, clock=lambda: now[0])
    assert lim.try_acquire() and lim.try_acquire() and not lim.try_acquire() and lim.remaining == 0
    now[0] += 86400
    assert lim.remaining == 2 and lim.try_acquire()


def test_public_demo_forces_production_mode_and_caps_llm_requests(engine, monkeypatch):
    modes = []
    real_retrieve = engine.retriever.retrieve
    monkeypatch.setattr(engine.retriever, "retrieve", lambda q, mode="hybrid_rerank", **k: (
        modes.append(mode), real_retrieve(q, mode=mode, **k))[1])
    monkeypatch.setattr(engine, "s", replace(engine.s, public_demo=True))
    monkeypatch.setattr(engine, "limiter", DailyLimiter(2))
    engine.cache.clear()

    a = engine.ask("Pump seal is leaking water badly", mode="dense", use_cache=False)
    assert set(modes) == {"hybrid_rerank"} and a.route in {"small", "large"}     # "dense" was overridden
    engine.ask("Conveyor belt keeps running to one side", mode="sparse")
    assert engine.ask("Idler bearing seized on the return side").route == "limited"
    again = engine.ask("Pump seal is leaking water badly", use_cache=False)       # cache forced on
    assert again.route == "cache"                                                  # hits are not counted


def test_short_questions_never_reach_the_llm(engine, monkeypatch):
    calls = []
    monkeypatch.setattr(engine.llm, "stream", lambda *a, **k: calls.append(1) or iter(()))
    for q in ["what is the", "???", "pump"]:
        a = engine.ask(q, use_cache=False)
        assert a.route == "blocked" and "too short" in a.text
    assert calls == []


# ------------------------------------------------------------------ H2 robust ingestion
def _bad_pdfs(folder):
    import pymupdf

    (folder / "corrupt.pdf").write_bytes(b"%PDF-1.4 this is not a real pdf")
    d = pymupdf.open(); d.new_page().insert_text((72, 72), "Valve maintenance steps.", fontsize=11)
    d.save(folder / "encrypted.pdf", encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw"); d.close()
    d = pymupdf.open(); p = d.new_page(); p.insert_image(p.rect, stream=_png(300, 300)); d.save(folder / "scanned.pdf")
    d.close()


def test_bad_documents_are_skipped_listed_and_saved(tmp_path, settings):
    from forgemind.retrieval.embeddings import HashingEmbedder
    from forgemind.retrieval.knowledge_base import KnowledgeBase

    docs = tmp_path / "docs"; docs.mkdir()
    (docs / "pumps.md").write_text("# Pumps\n\n## Seal leak\n\nReplace the mechanical seal and check the shaft sleeve "
                                   "for wear before restarting the pump.\n", encoding="utf-8")
    _bad_pdfs(docs)
    kb = KnowledgeBase.build(docs, HashingEmbedder(), replace(settings, docs_dir=docs))
    reasons = {s["file"]: s["reason"] for s in kb.skipped}
    assert len(kb.chunks) >= 1 and set(reasons) == {"corrupt.pdf", "encrypted.pdf", "scanned.pdf"}
    assert "encrypted" in reasons["encrypted.pdf"] and "no extractable text" in reasons["scanned.pdf"]
    kb.save(tmp_path / "index")
    meta = json.loads((tmp_path / "index" / "meta.json").read_text(encoding="utf-8"))
    assert len(meta["skipped_documents"]) == 3
    assert len(KnowledgeBase.load(tmp_path / "index").skipped) == 3


def test_build_fails_only_when_no_document_loads(tmp_path, settings):
    from forgemind.retrieval.embeddings import HashingEmbedder
    from forgemind.retrieval.knowledge_base import KnowledgeBase

    docs = tmp_path / "docs"; docs.mkdir()
    _bad_pdfs(docs)
    with pytest.raises(ValueError, match="No documents could be loaded.*3 file"):
        KnowledgeBase.build(docs, HashingEmbedder(), replace(settings, docs_dir=docs))


# ------------------------------------------------------------------ uploads
def test_open_image_rejects_bad_uploads():
    assert open_image(_png()).size == (64, 64)
    for bad in [b"", b"hello world", b"%PDF-1.4\n%%EOF", _png(6000, 5000, "L")]:       # last: 30 MP pixel bomb
        with pytest.raises(ValueError):
            open_image(bad)


def test_image_endpoint_rejects_bad_files_with_4xx(engine, monkeypatch):
    from forgemind.api import main

    monkeypatch.setattr(main.ForgeMind, "from_settings", classmethod(lambda cls, *a, **k: engine))
    with TestClient(main.app) as client:
        for name, data in [("empty.png", b""), ("text.png", b"hello"), ("doc.pdf", b"%PDF-1.4\n%%EOF")]:
            assert client.post("/ask/image", files={"file": (name, data, "image/png")}).status_code == 400
        assert client.post("/ask/image", files={"file": ("big.png", b"0" * (5 * 1024 * 1024 + 1),
                                                          "image/png")}).status_code == 413
        assert client.post("/ask/image", files={"file": ("ok.png", _png(), "image/png")}).status_code == 200
        health = client.get("/health").json()
        assert {"docs_dir", "skipped_documents", "min_relevance", "public_demo"} <= set(health)


def test_pipeline_turns_unreadable_image_into_a_message(engine, monkeypatch):
    class Strict:
        available = True

        def predict(self, data):
            open_image(data)

    monkeypatch.setattr(engine, "detector", Strict())
    a = engine.ask("", image=b"not an image", use_cache=False)
    assert a.route == "blocked" and "could not be read as an image" in a.text


# ------------------------------------------------------------------ H3 non-blocking image endpoint
def test_health_stays_fast_while_an_image_request_runs(engine, monkeypatch):
    import uvicorn

    from forgemind.api import main

    class SlowDetector:
        available = True

        def predict(self, data):
            time.sleep(2.5)                       # a slow model / LLM call
            return DefectResult("scratches", 0.9, 1.0)

    monkeypatch.setattr(main.ForgeMind, "from_settings", classmethod(lambda cls, *a, **k: engine))
    monkeypatch.setattr(engine, "detector", SlowDetector())
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(main.app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                httpx.get(f"{base}/health", timeout=1)
                break
            except httpx.HTTPError:
                time.sleep(0.05)
        slow = threading.Thread(target=lambda: httpx.post(
            f"{base}/ask/image", files={"file": ("a.png", _png(), "image/png")}, timeout=30))
        slow.start()
        time.sleep(0.3)                           # the image request is now inside the slow model
        t0 = time.perf_counter()
        assert httpx.get(f"{base}/health", timeout=10).status_code == 200
        assert time.perf_counter() - t0 < 1.0, "event loop was blocked by /ask/image"
        slow.join()
    finally:
        server.should_exit = True
        thread.join(timeout=5)


# ------------------------------------------------------------------ UI in public-demo mode
def test_ui_public_demo_hides_queries_and_controls(monkeypatch, tmp_path):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    from forgemind.config import get_settings

    root = Path(__file__).resolve().parent.parent
    monkeypatch.setenv("FM_PUBLIC_DEMO", "true")
    monkeypatch.setenv("FM_DEMO_MAX_QUESTIONS_PER_SESSION", "2")
    monkeypatch.setenv("FM_DOCS_DIR", str(root / "data" / "sample_docs"))
    monkeypatch.setenv("FM_INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("FM_METRICS_DB", str(tmp_path / "metrics.sqlite"))
    get_settings.cache_clear()
    try:
        at = AppTest.from_file(str(root / "ui" / "app.py"), default_timeout=120).run()
        assert not at.exception
        assert not [s for s in at.selectbox if s.label == "Retrieval mode"] and not at.toggle
        for q in ["Pump seal is leaking water", "Conveyor belt running to one side", "Motor bearing is noisy"]:
            at.chat_input[0].set_value(q).run()
        assert any("questions per session" in w.value for w in at.warning)       # third question refused
        assert not [d for d in at.dataframe if "query" in d.value.columns]         # no per-request query table
        db = (tmp_path / "metrics.sqlite").read_bytes()
        assert b"Pump seal" not in db and b"Conveyor belt" not in db
    finally:
        get_settings.cache_clear()
