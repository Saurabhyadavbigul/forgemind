"""Quota-safe evaluation: checkpoint, resume and --stop-on-quota (offline, no network)."""
import importlib.util
import json
import logging
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def run_eval(monkeypatch):
    spec = importlib.util.spec_from_file_location("run_eval_under_test", ROOT / "eval" / "run_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    yield mod
    for h in list(logging.getLogger("forgemind.agent.pipeline").handlers):   # each import adds a counter
        if type(h).__name__ == "_PipelineFailureCounter":
            logging.getLogger("forgemind.agent.pipeline").removeHandler(h)


GOLDEN = [
    {"id": "a", "question": "Pump seal is leaking water", "answerable": True},
    {"id": "b", "question": "Conveyor belt running to one side", "answerable": True},
    {"id": "c", "question": "What is the capital of France?", "answerable": False},
]
CONFIG = {"golden": "test", "llm": "offline", "reranker": "lexical", "judge": "offline-large"}


def _fail_once_on(monkeypatch, engine, question):
    """Make the pipeline log a generation fallback for one question, once (like a rate-limited call)."""
    real_ask, state = engine.ask, {"failed": False}

    def ask(q, *a, **k):
        if q == question and not state["failed"]:
            state["failed"] = True
            logging.getLogger("forgemind.agent.pipeline").error("generation failed on small tier: 429 TPD")
        return real_ask(q, *a, **k)

    monkeypatch.setattr(engine, "ask", ask)


def test_fallback_is_not_checkpointed_and_resume_retries_it(run_eval, engine, monkeypatch, tmp_path):
    ckpt = tmp_path / "ckpt.jsonl"
    _fail_once_on(monkeypatch, engine, "Conveyor belt running to one side")
    m1 = run_eval.eval_end_to_end(engine, GOLDEN, "offline-large", CONFIG, checkpoint=ckpt)
    saved = [json.loads(line)["id"] for line in ckpt.read_text(encoding="utf-8").splitlines()]
    assert saved == ["a", "c"] and m1["questions_scored"] == 2 and m1["questions"] == 3
    assert run_eval.FAILURES["pipeline_generation_failed"] == 1

    m2 = run_eval.eval_end_to_end(engine, GOLDEN, "offline-large", CONFIG, resume=True, checkpoint=ckpt)
    lines = [json.loads(line) for line in ckpt.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in lines] == ["a", "c", "b"] and m2["questions_scored"] == 3
    rec = lines[2]
    assert rec["judge"]["model"] == "offline-large" and rec["citations"] and "total" in rec["latency_ms"]
    assert m2["abstention_accuracy"] == 1.0 and m2["citation_rate"] == 1.0


def test_resume_ignores_records_from_another_config(run_eval, engine, tmp_path):
    ckpt = tmp_path / "ckpt.jsonl"
    run_eval.eval_end_to_end(engine, GOLDEN[:1], "offline-large", CONFIG, checkpoint=ckpt)
    other = {**CONFIG, "judge": "another-model"}
    m = run_eval.eval_end_to_end(engine, GOLDEN[:1], "another-model", other, resume=True, checkpoint=ckpt)
    assert m["questions_scored"] == 1 and len(ckpt.read_text(encoding="utf-8").splitlines()) == 2


def test_stop_on_quota_saves_progress_and_stops(run_eval, engine, monkeypatch, tmp_path):
    ckpt = tmp_path / "ckpt.jsonl"
    monkeypatch.setattr(run_eval, "STOP_ON_QUOTA", True)
    _fail_once_on(monkeypatch, engine, "Conveyor belt running to one side")
    with pytest.raises(run_eval.StopRun, match="stopped at b"):
        run_eval.eval_end_to_end(engine, GOLDEN, "offline-large", CONFIG, checkpoint=ckpt)
    assert [json.loads(line)["id"] for line in ckpt.read_text(encoding="utf-8").splitlines()] == ["a"]


def test_gate_fails_when_questions_are_missing(run_eval):
    report = {"retrieval": [{"mode": "hybrid_rerank", "hit@5": 1.0}],
              "end_to_end": {"questions": 3, "questions_scored": 2}}
    assert any("2/3" in f for f in run_eval.gate(report, {}))
