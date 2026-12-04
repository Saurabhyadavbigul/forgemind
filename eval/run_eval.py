"""Evaluation + ablation study.

    python eval/run_eval.py                 # full run, writes eval/reports/latest.{json,md}
    python eval/run_eval.py --gate          # also exit 1 if metrics fall below eval/thresholds.json (CI)
    python eval/run_eval.py --retrieval-only
    python eval/run_eval.py --delay 2           # pause between LLM calls (free-tier rate limits)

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
from forgemind.llm.client import LLMError, complete    # noqa: E402
from forgemind.retrieval.retriever import MODES        # noqa: E402

EVAL_DIR = ROOT / "eval"
LLM_DELAY_S = 0.0                    # set by --delay
FAILURES = {"rewrite": 0, "judge": 0, "answer": 0}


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
def judge(fm: ForgeMind, answer_text: str, context: str) -> tuple[int, int]:
    try:
        raw, _ = complete(fm.llm, prompts.judge_messages(answer_text, context), fm.model_for("large"), 200, 0.0)
    except LLMError as exc:
        FAILURES["judge"] += 1
        print(f"  judge failed: {exc}")
        return 0, 0
    finally:
        pause()
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
        return int(d.get("supported", 0)), int(d.get("total", 0))
    except (ValueError, TypeError):
        return 0, 0


def eval_end_to_end(fm: ForgeMind, golden: list[dict]) -> dict:
    correct_abstain, cited, answered = 0, 0, 0
    supported = total_claims = 0
    lat, ttft, cost, small = [], [], 0.0, 0
    for g in golden:
        try:
            ans = fm.ask(g["question"], use_cache=False)
        except Exception as exc:          # one broken question must not stop the run
            FAILURES["answer"] += 1
            print(f"  answer failed for {g['id']}: {exc}")
            continue
        finally:
            pause()
        abstained = ans.route == "abstain"
        correct_abstain += int(abstained != g["answerable"])
        lat.append(ans.latency_ms["total"])
        if "time_to_first_token" in ans.latency_ms:
            ttft.append(ans.latency_ms["time_to_first_token"])
        cost += ans.usage.cost_usd
        small += int(ans.route == "small")
        if not abstained and g["answerable"]:
            answered += 1
            cited += int(bool(re.search(r"\[\d+\]", ans.text)))
            ctx = "\n\n".join(c["text"] for c in ans.citations)
            s, t = judge(fm, ans.text, ctx)
            supported, total_claims = supported + s, total_claims + t
    n = len(golden)
    return {
        "questions": n,
        "faithfulness": round(supported / total_claims, 3) if total_claims else None,
        "abstention_accuracy": round(correct_abstain / n, 3),
        "citation_rate": round(cited / answered, 3) if answered else None,
        "p50_ms": round(percentile(lat, 50), 1),
        "p95_ms": round(percentile(lat, 95), 1),
        "p50_time_to_first_token_ms": round(percentile(ttft, 50), 1) if ttft else None,
        "cost_usd_per_100_queries": round(cost / n * 100, 5),
        "small_model_share": round(small / n, 3),
    }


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


def to_markdown(report: dict) -> str:
    rows = report["retrieval"]
    keys = list(rows[0].keys())
    md = [f"# ForgeMind evaluation ({report['run_at']})", "",
          f"Embedder: `{report['embedder']}` · Reranker: `{report['reranker']}` · LLM: `{report['llm']}`", "",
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
    args = ap.parse_args()
    global LLM_DELAY_S
    LLM_DELAY_S = args.delay

    fm = ForgeMind.from_settings(replace(get_settings()), track=False)
    golden = load_golden(args.golden)
    report = {
        "run_at": time.strftime("%Y-%m-%d %H:%M"),
        "embedder": fm.embedder.name,
        "reranker": getattr(fm.retriever.reranker, "name", "none"),
        "llm": f"{fm.llm.provider}: {fm.model_for('small')} / {fm.model_for('large')}",
        "retrieval": eval_retrieval(fm, golden, args.k),
    }
    if not args.retrieval_only:
        report["end_to_end"] = eval_end_to_end(fm, golden)
        report["cache"] = eval_cache(fm, golden)
    report["llm_failures"] = dict(FAILURES)

    out = EVAL_DIR / "reports"
    out.mkdir(exist_ok=True)
    (out / "latest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "latest.md").write_text(to_markdown(report), encoding="utf-8")
    print(to_markdown(report))

    if args.gate:
        failures = gate(report, json.loads((EVAL_DIR / "thresholds.json").read_text(encoding="utf-8")))
        if failures:
            print("EVAL GATE FAILED:\n  " + "\n  ".join(failures))
            sys.exit(1)
        print("Eval gate passed.")


if __name__ == "__main__":
    main()
