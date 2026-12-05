"""Evaluation + ablation study.

    python eval/run_eval.py                 # full run, writes eval/reports/latest.{json,md}
    python eval/run_eval.py --gate          # also exit 1 if metrics fall below eval/thresholds.json (CI)
    python eval/run_eval.py --retrieval-only
    python eval/run_eval.py --delay 2           # pause between LLM calls (free-tier rate limits)
    python eval/run_eval.py --skip-cache-eval   # skip the cache replay (it doubles token usage)
    python eval/run_eval.py --resume --stop-on-quota   # quota-safe: continue from the checkpoint, stop on a daily limit
    python eval/run_eval.py --judge-model MODEL      # judge with another model (separate quota)
    python eval/run_eval.py --list-models            # chat models available to the API key

Every end-to-end question is written to eval/reports/e2e_checkpoint_<golden>.jsonl (one file per
golden set, so runs on different sets never overwrite each other) as soon as it is answered and judged. A question whose LLM call failed or fell back is not written, so --resume
retries it. Final end-to-end metrics are computed from the checkpoint only, so a degraded answer
never enters them.

Retrieval metrics (per mode, answerable questions only)
    Hit@k   share of questions with at least one relevant chunk in the top k
    MRR     mean of 1 / rank of the first relevant chunk
    Recall@k share of the labelled relevant sections found in the top k
End-to-end metrics (production mode)
    faithfulness        supported claims / total claims, judged by an LLM (offline: lexical judge)
    abstention accuracy answers answerable questions, abstains on out-of-scope ones
    citation rate       answered questions that carry at least one valid citation
    latency p50 / p95, cost
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgemind.agent.pipeline import ForgeMind          # noqa: E402
from forgemind.config import get_settings              # noqa: E402
from forgemind.llm import prompts                      # noqa: E402
from forgemind.llm.client import LLMError, QuotaExceeded, build_llm, complete  # noqa: E402
from forgemind.retrieval.retriever import MODES        # noqa: E402

EVAL_DIR = ROOT / "eval"
REPORTS = EVAL_DIR / "reports"
E2E_CHECKPOINT = REPORTS / "e2e_checkpoint.jsonl"              # default for direct callers (tests)
RETRIEVAL_CHECKPOINT = REPORTS / "retrieval_checkpoint.json"
LLM_DELAY_S = 0.0                    # set by --delay
STOP_ON_QUOTA = False                # set by --stop-on-quota
PIPELINE_ERRORS: list[str] = []      # pipeline-internal LLM errors since the last reset
FAILURES = {"rewrite": 0, "judge": 0, "answer": 0, "pipeline_rewrite_skipped": 0, "pipeline_generation_failed": 0}


class _PipelineFailureCounter(logging.Handler):
    """Count LLM errors the pipeline recovers from internally (skipped rewrite, generation fallback),
    so a run degraded by rate limits is visible in the report instead of looking clean."""

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if msg.startswith("query rewrite skipped"):
            FAILURES["pipeline_rewrite_skipped"] += 1
            PIPELINE_ERRORS.append(msg)
        elif msg.startswith("generation failed"):
            FAILURES["pipeline_generation_failed"] += 1
            PIPELINE_ERRORS.append(msg)


logging.getLogger("forgemind.agent.pipeline").addHandler(_PipelineFailureCounter())


class StopRun(Exception):
    """--stop-on-quota: a daily limit or a pipeline fallback was hit; progress is in the checkpoint."""


def pause() -> None:
    if LLM_DELAY_S > 0:
        time.sleep(LLM_DELAY_S)


def load_golden(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def is_relevant(chunk, labels: list[dict]) -> int | None:
    for i, lab in enumerate(labels):
        if chunk.doc_id == lab["doc"] and lab["section"].lower() in chunk.section.lower():
            return i
    return None


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))]


# --------------------------------------------------------------------------- retrieval
def eval_retrieval(fm: ForgeMind, golden: list[dict], k: int) -> list[dict]:
    rows = []
    answerable = [g for g in golden if g["answerable"]]
    variants = [(m, False) for m in MODES] + [("hybrid_rerank", True)]
    for mode, rewrite in variants:
        hits, rr, recall, lat = [], [], [], []
        for g in answerable:
            queries = [g["question"]]
            if rewrite:
                try:
                    rw, _ = complete(fm.llm, prompts.rewrite_messages(g["question"]), fm.model_for("small"), 60, 0.0)
                    if rw.strip():
                        queries.append(rw.strip().splitlines()[0])
                except LLMError as exc:
                    FAILURES["rewrite"] += 1
                    print(f"  rewrite failed for {g['id']}: {exc}")
                    if STOP_ON_QUOTA and isinstance(exc, QuotaExceeded):
                        raise StopRun(f"daily quota hit during the retrieval rewrite ablation: {exc}") from exc
                pause()
            t = time.perf_counter()
            res = fm.retriever.retrieve(queries, mode=mode, k=k)
            lat.append((time.perf_counter() - t) * 1000)
            matches = [is_relevant(r.chunk, g["relevant"]) for r in res.items]
            first = next((i for i, m in enumerate(matches, 1) if m is not None), None)
            hits.append(1.0 if first else 0.0)
            rr.append(1.0 / first if first else 0.0)
            recall.append(len({m for m in matches if m is not None}) / len(g["relevant"]))
        rows.append({
            "mode": mode + (" + rewrite" if rewrite else ""),
            f"hit@{k}": round(statistics.mean(hits), 3),
            "mrr": round(statistics.mean(rr), 3),
            f"recall@{k}": round(statistics.mean(recall), 3),
            "p50_ms": round(percentile(lat, 50), 2),
        })
    return rows


# --------------------------------------------------------------------------- end to end
def judge(fm: ForgeMind, answer_text: str, context: str, model: str) -> tuple[int, int]:
    """Return (supported claims, total claims). Raises LLMError if the judge call fails."""
    try:
        raw, _ = complete(fm.llm, prompts.judge_messages(answer_text, context), model, 200, 0.0)
    except LLMError:
        FAILURES["judge"] += 1
        raise
    finally:
        pause()
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
        return int(d.get("supported", 0)), int(d.get("total", 0))
    except (ValueError, TypeError):
        return 0, 0


def run_question(fm: ForgeMind, g: dict, judge_model: str) -> tuple[dict | None, list[str]]:
    """Answer and judge one question. Returns (record, errors); record is None if any LLM call failed."""
    PIPELINE_ERRORS.clear()
    try:
        ans = fm.ask(g["question"], use_cache=False)
    except Exception as exc:          # one broken question must not stop the run
        FAILURES["answer"] += 1
        return None, [f"answer failed: {exc}"]
    finally:
        pause()
    if PIPELINE_ERRORS:               # skipped rewrite or generation fallback: not a clean answer
        return None, list(PIPELINE_ERRORS)
    abstained = ans.route == "abstain"
    rec = {
        "id": g.get("id") or g["question"], "question": g["question"], "answerable": g["answerable"],
        "route": ans.route, "abstained": abstained, "text": ans.text,
        # passage text is kept so scripts/judge_review.py can show exactly what the judge saw
        "citations": [{"n": c["n"], "citation": c["citation"], "chunk_id": c["chunk_id"], "text": c["text"]}
                      for c in ans.citations],
        "cited": bool(re.search(r"\[\d+\]", ans.text)),
        "latency_ms": ans.latency_ms,
        "usage": {"model": ans.usage.model, "prompt_tokens": ans.usage.prompt_tokens,
                  "completion_tokens": ans.usage.completion_tokens, "cost_usd": ans.usage.cost_usd},
        "judge": None,
    }
    if not abstained and g["answerable"]:
        try:
            s, t = judge(fm, ans.text, "\n\n".join(c["text"] for c in ans.citations), judge_model)
        except LLMError as exc:
            return None, [f"judge failed: {exc}"]
        rec["judge"] = {"model": judge_model, "supported": s, "total": t}
    return rec, []


def load_checkpoint(path: Path, config: dict) -> dict[str, dict]:
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("config") == config:
                    done[rec["id"]] = rec
    return done


def e2e_metrics(records: list[dict], n_questions: int) -> dict:
    n = len(records)
    answered = [r for r in records if r["judge"] is not None]
    supported = sum(r["judge"]["supported"] for r in answered)
    total_claims = sum(r["judge"]["total"] for r in answered)
    lat = [r["latency_ms"]["total"] for r in records]
    ttft = [r["latency_ms"]["time_to_first_token"] for r in records if "time_to_first_token" in r["latency_ms"]]
    cost = sum(r["usage"]["cost_usd"] for r in records)
    return {
        "questions": n_questions,
        "questions_scored": n,
        "faithfulness": round(supported / total_claims, 3) if total_claims else None,
        "abstention_accuracy": round(sum(r["abstained"] != r["answerable"] for r in records) / n, 3) if n else None,
        "citation_rate": round(sum(r["cited"] for r in answered) / len(answered), 3) if answered else None,
        "p50_ms": round(percentile(lat, 50), 1),
        "p95_ms": round(percentile(lat, 95), 1),
        "p50_time_to_first_token_ms": round(percentile(ttft, 50), 1) if ttft else None,
        "cost_usd_per_100_queries": round(cost / n * 100, 5) if n else None,
        "small_model_share": round(sum(r["route"] == "small" for r in records) / n, 3) if n else None,
    }


def eval_end_to_end(fm: ForgeMind, golden: list[dict], judge_model: str, config: dict,
                    resume: bool = False, checkpoint: Path = E2E_CHECKPOINT) -> dict:
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if resume:
        done = load_checkpoint(checkpoint, config)
        print(f"Resuming: {len(done)} question(s) already in {checkpoint.name}")
    else:
        checkpoint.unlink(missing_ok=True)
        done = {}
    with checkpoint.open("a", encoding="utf-8") as f:
        for g in golden:
            qid = g.get("id") or g["question"]
            if qid in done:
                continue
            rec, errors = run_question(fm, g, judge_model)
            if rec is None:
                print(f"  {qid} not saved (will be retried on --resume): {errors[0][:300]}")
                if STOP_ON_QUOTA:
                    raise StopRun(f"stopped at {qid}: {errors[0][:300]}")
                continue
            rec["config"] = config
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done[qid] = rec
    order = [g.get("id") or g["question"] for g in golden]
    return e2e_metrics([done[q] for q in order if q in done], len(golden))


def eval_cache(fm: ForgeMind, golden: list[dict]) -> dict:
    """Replay the question set twice with the cache on: the second pass simulates repeat traffic."""
    if fm.cache is None:
        return {}
    fm.cache.clear()
    passes = []
    for _ in range(2):
        lat, cost = [], 0.0
        for g in golden:
            a = fm.ask(g["question"], use_cache=True)
            if not a.cache_hit:
                pause()
            lat.append(a.latency_ms["total"])
            cost += a.usage.cost_usd
        passes.append((statistics.mean(lat), cost))
    (l1, c1), (l2, c2) = passes
    return {"first_pass_avg_ms": round(l1, 1), "repeat_pass_avg_ms": round(l2, 2),
            "latency_reduction_pct": round(100 * (1 - l2 / l1), 1) if l1 else None,
            "cost_first_pass_usd": round(c1, 6), "cost_repeat_pass_usd": round(c2, 6)}


def checkpoint_paths(golden_path: Path) -> tuple[Path, Path]:
    """(end-to-end, retrieval) checkpoint files for one golden set."""
    stem = golden_path.stem
    return REPORTS / f"e2e_checkpoint_{stem}.jsonl", REPORTS / f"retrieval_checkpoint_{stem}.json"


def retrieval_with_checkpoint(fm: ForgeMind, golden: list[dict], k: int, config: dict, resume: bool,
                              checkpoint: Path = RETRIEVAL_CHECKPOINT) -> list[dict]:
    """The ablation includes a rewrite variant (one LLM call per question): reuse a clean earlier result on --resume."""
    key = {**config, "k": k}
    if resume and checkpoint.exists():
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved.get("config") == key:
            print(f"Resuming: retrieval ablation loaded from {checkpoint.name}")
            return saved["rows"]
    before = FAILURES["rewrite"]
    rows = eval_retrieval(fm, golden, k)
    if FAILURES["rewrite"] == before:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_text(json.dumps({"config": key, "rows": rows}, indent=1), encoding="utf-8")
    return rows


def list_models() -> None:
    """Print the chat models the configured API key can use (GET /models)."""
    llm = build_llm(get_settings().llm_provider)
    if not hasattr(llm, "http"):
        print("offline provider: no remote models")
        return
    resp = llm.http.get("/models")
    resp.raise_for_status()
    skip = ("whisper", "tts", "guard", "playai", "orpheus", "distil")
    models = sorted(m["id"] for m in resp.json().get("data", []) if m.get("active", True))
    print("Chat models available to this key:")
    for m in models:
        if not any(x in m.lower() for x in skip):
            print("  " + m)


def to_markdown(report: dict) -> str:
    rows = report["retrieval"]
    keys = list(rows[0].keys())
    md = [f"# ForgeMind evaluation ({report['run_at']})", "",
          f"Embedder: `{report['embedder']}` · Reranker: `{report['reranker']}` · LLM: `{report['llm']}`"
          + (f" · Judge: `{report['judge']}`" if report.get("judge") else ""), "",
          "## Retrieval ablation", "", "| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    for section in ("end_to_end", "cache", "llm_failures"):
        if report.get(section):
            md += ["", f"## {section.replace('_', ' ').title()}", ""]
            md += [f"- **{k}**: {v}" for k, v in report[section].items()]
    return "\n".join(md) + "\n"


def gate(report: dict, thresholds: dict) -> list[str]:
    failures = []
    prod = next(r for r in report["retrieval"] if r["mode"] == "hybrid_rerank")
    flat = {**{f"retrieval.{k}": v for k, v in prod.items()},
            **{f"end_to_end.{k}": v for k, v in (report.get("end_to_end") or {}).items()}}
    e2e = report.get("end_to_end") or {}
    if e2e and e2e.get("questions_scored", 0) < e2e.get("questions", 0):
        failures.append(f"only {e2e['questions_scored']}/{e2e['questions']} questions were answered cleanly")
    for key, rule in thresholds.items():
        value = flat.get(key)
        if value is None:            # a missing metric is a failure, never a silent pass
            failures.append(f"{key} is missing from the report")
            continue
        if "min" in rule and value < rule["min"]:
            failures.append(f"{key} = {value} < min {rule['min']}")
        if "max" in rule and value > rule["max"]:
            failures.append(f"{key} = {value} > max {rule['max']}")
    return failures


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", type=Path, default=EVAL_DIR / "golden_set.jsonl")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--delay", type=float, default=0.0, help="seconds to wait between LLM calls")
    ap.add_argument("--skip-cache-eval", action="store_true", help="skip the cache replay pass (saves tokens)")
    ap.add_argument("--resume", action="store_true", help="skip questions already in the checkpoint")
    ap.add_argument("--stop-on-quota", action="store_true",
                    help="save progress and exit on a daily quota error or any pipeline fallback")
    ap.add_argument("--judge-model", help="model for the faithfulness judge (default: the large model)")
    ap.add_argument("--list-models", action="store_true", help="print chat models available to the API key and exit")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")   # keep pipeline errors visible
    global LLM_DELAY_S, STOP_ON_QUOTA
    LLM_DELAY_S, STOP_ON_QUOTA = args.delay, args.stop_on_quota
    if args.list_models:
        list_models()
        return

    fm = ForgeMind.from_settings(replace(get_settings()), track=False)
    golden = load_golden(args.golden)
    judge_model = args.judge_model or fm.model_for("large")
    llm = f"{fm.llm.provider}: {fm.model_for('small')} / {fm.model_for('large')}"
    reranker = getattr(fm.retriever.reranker, "name", "none")
    config = {"golden": args.golden.name, "llm": llm, "reranker": reranker, "judge": judge_model}
    report = {
        "run_at": time.strftime("%Y-%m-%d %H:%M"),
        "embedder": fm.embedder.name,
        "reranker": reranker,
        "llm": llm,
        "judge": judge_model,
    }
    e2e_ckpt, retrieval_ckpt = checkpoint_paths(args.golden)
    try:
        report["retrieval"] = retrieval_with_checkpoint(fm, golden, args.k, config, args.resume, retrieval_ckpt)
        if not args.retrieval_only:
            report["end_to_end"] = eval_end_to_end(fm, golden, judge_model, config, args.resume, e2e_ckpt)
            if not args.skip_cache_eval:
                report["cache"] = eval_cache(fm, golden)
    except StopRun as exc:
        print(f"\nSTOPPED (--stop-on-quota): {exc}\nProgress is saved in {e2e_ckpt}. "
              "Run the same command with --resume once the quota resets.")
        sys.exit(3)
    report["llm_failures"] = dict(FAILURES)

    out = REPORTS
    out.mkdir(exist_ok=True)
    report["golden"] = args.golden.name
    for name in ("latest", args.golden.stem):          # latest.* for the UI, <golden>.* so runs do not overwrite
        (out / f"{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out / f"{name}.md").write_text(to_markdown(report), encoding="utf-8")
    print(to_markdown(report))

    if args.gate:
        failures = gate(report, json.loads((EVAL_DIR / "thresholds.json").read_text(encoding="utf-8")))
        if failures:
            print("EVAL GATE FAILED:\n  " + "\n  ".join(failures))
            sys.exit(1)
        print("Eval gate passed.")


if __name__ == "__main__":
    main()
