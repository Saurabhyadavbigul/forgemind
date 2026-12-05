"""Request tracking in SQLite (one row per request, stage timings as JSON).

SQLite in WAL mode handles hundreds of writes per second from one process,
which is plenty for this app, and needs no server. The dashboard reads the
same file. Swap for Postgres or Langfuse later without changing the pipeline.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

import pandas as pd

from forgemind.schemas import Answer

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id TEXT PRIMARY KEY,
    ts REAL NOT NULL,
    query TEXT,
    route TEXT,
    model TEXT,
    cache_hit INTEGER,
    total_ms REAL,
    stages TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    cost_usd REAL,
    confidence REAL,
    n_citations INTEGER,
    defect TEXT,
    feedback INTEGER
);
CREATE INDEX IF NOT EXISTS idx_requests_ts ON requests(ts);
"""


def hash_query(query: str) -> str:
    return "sha256:" + hashlib.sha256(query.encode("utf-8")).hexdigest()


class Tracker:
    """`hash_queries=True` (public demo) stores a SHA-256 of each question instead of its text,
    so repeat questions can still be counted but nobody can read what visitors asked."""

    def __init__(self, db_path: Path, hash_queries: bool = False):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self.hash_queries = hash_queries
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(SCHEMA)

    def log(self, answer: Answer, confidence: float | None) -> str:
        rid = uuid.uuid4().hex[:12]
        query = hash_query(answer.query) if self.hash_queries else answer.query[:500]
        # stages: per-stage timings plus the detected language and the search translation
        # (the translation reveals the question, so it is hashed like the query on a public demo)
        stages: dict = {**answer.latency_ms, "language": answer.language}
        if answer.translated_query:
            stages["translated_query"] = (hash_query(answer.translated_query) if self.hash_queries
                                          else answer.translated_query[:500])
        row = (
            rid, time.time(), query, answer.route, answer.usage.model, int(answer.cache_hit),
            answer.latency_ms.get("total", 0.0), json.dumps(stages, ensure_ascii=False),
            answer.usage.prompt_tokens, answer.usage.completion_tokens, answer.usage.cost_usd,
            confidence, len(answer.citations), (answer.defect or {}).get("label"), None,
        )
        with self._lock:
            self._conn.execute("INSERT INTO requests VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", row)
            self._conn.commit()
        return rid

    def feedback(self, request_id: str, positive: bool) -> bool:
        with self._lock:
            cur = self._conn.execute("UPDATE requests SET feedback=? WHERE id=?", (1 if positive else -1, request_id))
            self._conn.commit()
        return cur.rowcount == 1

    def frame(self, since_s: float | None = None) -> pd.DataFrame:
        q, args = "SELECT * FROM requests", ()
        if since_s:
            q, args = q + " WHERE ts >= ?", (time.time() - since_s,)
        with self._lock:
            return pd.read_sql_query(q + " ORDER BY ts", self._conn, params=args)

    def summary(self) -> dict:
        df = self.frame()
        if df.empty:
            return {"requests": 0}
        llm = df[df.cache_hit == 0]
        fb = df.feedback.dropna()
        return {
            "requests": int(len(df)),
            "cache_hit_rate": round(float(df.cache_hit.mean()), 3),
            "p50_ms": round(float(df.total_ms.quantile(0.5)), 1),
            "p95_ms": round(float(df.total_ms.quantile(0.95)), 1),
            "total_cost_usd": round(float(df.cost_usd.sum()), 6),
            "avg_cost_per_llm_call_usd": round(float(llm.cost_usd.mean()), 6) if len(llm) else 0.0,
            "small_model_share": round(float((df.route == "small").mean()), 3),
            "abstain_rate": round(float((df.route == "abstain").mean()), 3),
            "positive_feedback_rate": round(float((fb > 0).mean()), 3) if len(fb) else None,
        }
