"""Batch 2: held-out set, threshold calibration, overlap report, judge review tool (offline, no LLM)."""
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HELDOUT = ROOT / "eval" / "golden_heldout.jsonl"
CHUNKS = ROOT / "data" / "index" / "chunks.jsonl"


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


calib = _load("calibrate_threshold_ut", "scripts/calibrate_threshold.py")
overlap = _load("question_overlap_ut", "scripts/question_overlap.py")
judge_review = _load("judge_review_ut", "scripts/judge_review.py")


# --------------------------------------------------------------------------- held-out set
def _heldout() -> list[dict]:
    return [json.loads(l) for l in HELDOUT.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_heldout_keeps_question_wording_and_traps():
    src = [l.rstrip("\r\n") for l in (ROOT / "eval" / "my_questions.txt").read_text(encoding="utf-8").splitlines()
           if l.strip()]
    gold = _heldout()
    assert len(gold) == len(src) == 25
    for line, g in zip(src, gold):
        trap = line.rstrip().endswith("[TRAP]")
        assert g["question"] == re.sub(r"\s*\[TRAP\]\s*$", "", line)      # wording unchanged
        assert g["answerable"] is not trap
        assert bool(g["relevant"]) is not trap
    assert sum(not g["answerable"] for g in gold) == 5
    assert len({g["id"] for g in gold}) == 25


def test_heldout_labels_match_the_real_index():
    if not CHUNKS.exists() or "doe_motors.pdf" not in CHUNKS.read_text(encoding="utf-8")[:2_000_000]:
        pytest.skip("real-manual index not built here (CI uses the sample docs)")
    chunks = [json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines() if l.strip()]
    norm = lambda t: re.sub(r"\s+", " ", t).strip().lower()           # noqa: E731
    for g in _heldout():
        for lab in g["relevant"]:
            under = [c for c in chunks if c["doc_id"] == lab["doc"] and lab["section"].lower() in c["section"].lower()]
            assert under, (g["id"], lab)
        if g["answerable"]:
            assert any(norm(g["evidence"]) in norm(c["text"]) for c in chunks), g["id"]


# --------------------------------------------------------------------------- threshold calibration
ROWS = [(0.9, True), (0.5, True), (0.03, True), (0.004, True), (0.0006, True),     # answerable
        (0.08, False), (0.002, False), (0.0001, False), (0.00001, False)]            # unanswerable


def test_choose_threshold_maximises_accuracy_and_sits_inside_the_gap():
    t = calib.choose_threshold(ROWS)
    best = max(calib.accuracy(ROWS, x) for x in [s for s, _ in ROWS] + [0.0, 1.0])
    assert calib.accuracy(ROWS, t) == pytest.approx(best)
    # (0.0001, 0.0006) and (0.002, 0.004) both give 7/9; the wider gap (log ratio 6 vs 2) wins
    assert 0.0001 < t < 0.0006
    assert t == pytest.approx((0.0001 * 0.0006) ** 0.5)          # geometric middle of the gap
    assert calib.accuracy(ROWS, t) == pytest.approx(7 / 9)


def test_leave_one_out_is_never_above_in_sample():
    assert calib.leave_one_out(ROWS) <= calib.accuracy(ROWS, calib.choose_threshold(ROWS))


def test_bootstrap_range_is_ordered_and_reproducible():
    lo, hi = calib.bootstrap_range(ROWS, n=200, seed=1)
    assert lo <= hi
    assert (lo, hi) == calib.bootstrap_range(ROWS, n=200, seed=1)


def test_perfectly_separable_scores_give_full_accuracy():
    rows = [(0.9, True), (0.5, True), (0.01, False), (0.001, False)]
    t = calib.choose_threshold(rows)
    assert calib.accuracy(rows, t) == 1.0 and calib.leave_one_out(rows) == 1.0


def test_calibration_script_never_uses_a_live_llm():
    import os
    assert os.environ.get("FM_LLM_PROVIDER") == "offline"       # forced at import time by the script


# --------------------------------------------------------------------------- overlap
def test_overlap_ignores_hinglish_fillers_and_counts_shared_words():
    stem = overlap._stem
    assert overlap.content("pump ki bypass line khuli hai kya") == {stem(w) for w in ("pump", "bypass", "line", "khuli")}
    assert overlap.overlap("pump bypass line", "Bypass line wastes pump energy") == pytest.approx(1.0)
    assert overlap.overlap("motor overheating", "air receiver storage") == 0.0


def test_overlap_report_uses_the_evidence_chunk(tmp_path):
    chunks = [{"chunk_id": "a::0", "doc_id": "a.pdf", "section": "Leaks", "text": "[a | Leaks]\nleaks waste air"},
              {"chunk_id": "a::1", "doc_id": "a.pdf", "section": "Other", "text": "[a | Other]\nnothing here"}]
    g = tmp_path / "g.jsonl"
    g.write_text(json.dumps({"id": "x", "question": "air leaks kya hai", "answerable": True,
                             "relevant": [{"doc": "a.pdf", "section": "Leaks"}], "evidence": "leaks waste"}) + "\n"
                 + json.dumps({"id": "y", "question": "cricket score", "answerable": False, "relevant": []}) + "\n",
                 encoding="utf-8")
    r = overlap.report(g, chunks, n_random=2)
    assert r["answerable"] == 1 and r["gold_overlap_mean"] == 1.0


# --------------------------------------------------------------------------- judge review
def _checkpoint(tmp_path: Path, n: int = 25) -> Path:
    recs = []
    for i in range(n):
        recs.append({"id": f"q{i:02d}", "question": f"question {i}?", "answerable": True, "route": "small",
                     "abstained": False, "text": f"Answer {i} [1].",
                     "citations": [{"n": 1, "citation": "Doc, p.1 - Sec", "chunk_id": "doc::1", "text": f"passage {i}"},
                                   {"n": 2, "citation": "Doc, p.2 - Other", "chunk_id": "doc::2", "text": "unused"}],
                     "judge": {"model": "judge-m", "supported": 2 if i % 3 else 1, "total": 2}})
    recs.append({"id": "abst", "question": "off topic", "answerable": False, "abstained": True, "text": "x",
                 "citations": [], "judge": None})
    p = tmp_path / "e2e_checkpoint_golden_x.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return p


def test_judge_review_samples_with_a_fixed_seed(tmp_path):
    ckpt = _checkpoint(tmp_path)
    a, b = tmp_path / "a.md", tmp_path / "b.md"
    assert judge_review.write_review(ckpt, 20, 7, a) == 20
    judge_review.write_review(ckpt, 20, 7, b)
    text = a.read_text(encoding="utf-8")
    assert text == b.read_text(encoding="utf-8")                        # same seed, same sample
    assert text.count("## J") == 20 and text.count(judge_review.HUMAN) == 20
    assert "`abst`" not in text                                          # only judged answers
    assert "passage" in text and "(cited)" in text and "**Judge:**" in text


def test_judge_review_score_computes_agreement(tmp_path):
    out = tmp_path / "r.md"
    judge_review.write_review(_checkpoint(tmp_path), 20, 7, out)
    text, marks = out.read_text(encoding="utf-8"), iter(["agree"] * 15 + ["disagree"] * 4)
    text = re.sub(re.escape(judge_review.HUMAN) + r"\n", lambda m: f"{judge_review.HUMAN} {next(marks, '')}\n", text)
    out.write_text(text, encoding="utf-8")
    r = judge_review.score(out)
    assert r["entries"] == 20 and r["marked"] == 19 and r["unmarked"] == 1
    assert r["agreement"] == pytest.approx(15 / 19, abs=1e-3)
    assert len(r["disagreed"]) == 4
    assert r["agreement_when_judge_says_all_supported"] is not None


def test_eval_checkpoints_are_separate_per_golden_set():
    run_eval = _load("run_eval_paths_ut", "eval/run_eval.py")
    a = run_eval.checkpoint_paths(Path("eval/golden_real.jsonl"))
    b = run_eval.checkpoint_paths(Path("eval/golden_heldout.jsonl"))
    assert set(a).isdisjoint(b)
    assert a[0].name == "e2e_checkpoint_golden_real.jsonl"
