"""Pick the abstain threshold (FM_MIN_RELEVANCE) on golden_real.jsonl and test it on the held-out set.

    python scripts/calibrate_threshold.py
    python scripts/calibrate_threshold.py --tune eval/golden_real.jsonl --heldout eval/golden_heldout.jsonl --json out.json

No LLM is called (FM_LLM_PROVIDER is forced to offline): the abstain decision uses the top rerank
score of the first retrieval pass, the same score the pipeline compares with the threshold.

1. Tune: on the tuning set only, choose the threshold that maximises abstention accuracy (answer the
   answerable questions, refuse the unanswerable ones). Ties go to the widest gap between scores,
   and the threshold is the geometric middle of that gap (scores span several orders of magnitude).
   Reported: in-sample accuracy, leave-one-out accuracy (threshold chosen without the question it
   is tested on) and a bootstrap 5-95% range of the threshold.
2. Held-out: abstention accuracy on the held-out set with that fixed threshold. Never tuned on it.
3. Retrieval on both sets: Hit@k and MRR per mode (dense, hybrid, hybrid_rerank), answerable questions only.

Each set is measured twice: "before" searches with the question as written, "after" applies the
pipeline's language step (Hinglish / Hindi detected -> search with [English translation, original];
the translation drives the rerank and the abstain score). English questions are not translated, so
for them before == after. The threshold is chosen on the tuning set's "after" scores and then fixed.

Translations come from eval/reports/translations_cache.json. Missing ones are only fetched from the
live small model with --allow-live-translation (at most --max-live calls), then saved to that file,
so reruns cost nothing.

Caveat: in the live pipeline an untranslated question whose first-pass score is low gets an LLM
rewrite and a second retrieval, which can raise its score. This script measures the first pass.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
from pathlib import Path

os.environ["FM_LLM_PROVIDER"] = "offline"        # never call a live LLM from this script

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODES = ("dense", "hybrid", "hybrid_rerank")


TRANSLATIONS = ROOT / "eval" / "reports" / "translations_cache.json"


def load_golden(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def is_relevant(chunk, labels: list[dict]) -> bool:
    """Same rule as eval/run_eval.py: same document, label text inside the chunk's section heading."""
    return any(chunk.doc_id == lab["doc"] and lab["section"].lower() in chunk.section.lower() for lab in labels)


# --------------------------------------------------------------------------- threshold maths
def accuracy(rows: list[tuple[float, bool]], threshold: float) -> float:
    """rows = (top score, answerable). Answer when score >= threshold."""
    return sum((s >= threshold) == ans for s, ans in rows) / len(rows) if rows else 0.0


def choose_threshold(rows: list[tuple[float, bool]]) -> float:
    """Threshold with the best accuracy on `rows`; ties go to the widest gap (in log space)."""
    eps = 1e-9
    scores = sorted({max(s, eps) for s, _ in rows})
    # candidate gaps: below everything, between neighbours, above everything
    gaps = [(scores[0] / 10, scores[0])] + list(zip(scores, scores[1:])) + [(scores[-1], scores[-1] * 10)]
    best, best_key = None, None
    for lo, hi in gaps:
        t = math.sqrt(lo * hi)
        key = (accuracy(rows, t), math.log(hi / lo))
        if best_key is None or key > best_key:
            best, best_key = t, key
    return best


def leave_one_out(rows: list[tuple[float, bool]]) -> float:
    hits = 0
    for i, (s, ans) in enumerate(rows):
        t = choose_threshold(rows[:i] + rows[i + 1:])
        hits += (s >= t) == ans
    return hits / len(rows)


def bootstrap_range(rows: list[tuple[float, bool]], n: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    ts = sorted(choose_threshold([rng.choice(rows) for _ in rows]) for _ in range(n))
    return ts[int(0.05 * (n - 1))], ts[int(0.95 * (n - 1))]


def sig(x: float, digits: int = 2) -> float:
    return float(f"{x:.{digits}g}")


# --------------------------------------------------------------------------- measurement
def queries_for(g: dict, english: dict[str, str | None] | None) -> list[str]:
    """Search queries for one question: as written (before) or after the pipeline's language step."""
    tr = (english or {}).get(g["id"])
    return [tr, g["question"]] if tr else [g["question"]]


def top_scores(fm, golden: list[dict], english: dict[str, str | None] | None = None) -> list[dict]:
    out = []
    for g in golden:
        res = fm.retriever.retrieve(queries_for(g, english), mode="hybrid_rerank")
        out.append({"id": g["id"], "answerable": g["answerable"], "score": float(res.confidence or 0.0)})
    return out


def retrieval_metrics(fm, golden: list[dict], k: int, english: dict[str, str | None] | None = None) -> dict[str, dict]:
    answerable = [g for g in golden if g["answerable"]]
    table = {}
    for mode in MODES:
        hits, rr = [], []
        for g in answerable:
            items = fm.retriever.retrieve(queries_for(g, english), mode=mode, k=k).items
            first = next((i for i, r in enumerate(items, 1) if is_relevant(r.chunk, g["relevant"])), None)
            hits.append(1.0 if first else 0.0)
            rr.append(1.0 / first if first else 0.0)
        table[mode] = {f"hit@{k}": round(statistics.mean(hits), 3), "mrr": round(statistics.mean(rr), 3)}
    return table


def translations(golden: list[dict], translator, live_budget: list[int]) -> tuple[dict, dict]:
    """(id -> English or None, {id: language}) using the pipeline's detector and the cached translator."""
    from forgemind.agent.language import detect_language
    out, langs = {}, {}
    for g in golden:
        lang = detect_language(g["question"])
        langs[g["id"]] = lang
        tr = None
        if lang != "en":
            tr = translator.cached(g["question"])
            if tr is None and live_budget[0] > 0:
                live_budget[0] -= 1
                tr, _ = translator.translate(g["question"])
        out[g["id"]] = tr
    return out, langs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tune", type=Path, default=ROOT / "eval" / "golden_real.jsonl")
    ap.add_argument("--heldout", type=Path, default=ROOT / "eval" / "golden_heldout.jsonl")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--translations", type=Path, default=TRANSLATIONS)
    ap.add_argument("--allow-live-translation", action="store_true",
                    help="fetch missing translations from the live small model (default: cache only)")
    ap.add_argument("--max-live", type=int, default=25, help="cap on live translation calls")
    ap.add_argument("--json", type=Path, help="also write the results to this file")
    args = ap.parse_args()

    from forgemind.agent.language import Translator
    from forgemind.agent.pipeline import ForgeMind
    from forgemind.config import get_settings
    from forgemind.llm.client import OfflineLLM, build_llm

    s = get_settings()
    fm = ForgeMind.from_settings(s, track=False)
    reranker = getattr(fm.retriever.reranker, "name", "none")
    if fm.retriever.reranker is None:
        sys.exit("No reranker configured: the abstain threshold only applies to hybrid_rerank.")
    tune, held = load_golden(args.tune), load_golden(args.heldout)

    if args.allow_live_translation:
        live_llm = build_llm("groq", s.llm_timeout_s)          # needs GROQ_API_KEY; never printed
        translator = Translator(live_llm, s.small_model, args.translations)
    else:
        translator = Translator(OfflineLLM(), s.small_model, args.translations)   # cache only
    budget = [args.max_live if args.allow_live_translation else 0]
    tune_en, tune_lang = translations(tune, translator, budget)
    held_en, held_lang = translations(held, translator, budget)
    live_used = (args.max_live - budget[0]) if args.allow_live_translation else 0

    # threshold: chosen on the tuning set as the pipeline sees it (after the language step), then fixed
    tune_scores = top_scores(fm, tune, tune_en)
    rows = [(r["score"], r["answerable"]) for r in tune_scores]
    t = sig(choose_threshold(rows))
    lo, hi = bootstrap_range(rows, args.bootstrap)
    configured = fm.min_relevance

    def errors(scored: list[dict], thr: float) -> dict:
        return {"answerable_refused": [r["id"] for r in scored if r["answerable"] and r["score"] < thr],
                "unanswerable_answered": [r["id"] for r in scored if not r["answerable"] and r["score"] >= thr]}

    def abstention(scored: list[dict]) -> dict:
        rws = [(r["score"], r["answerable"]) for r in scored]
        return {"accuracy_at_chosen": round(accuracy(rws, t), 3), "errors_at_chosen": errors(scored, t),
                "accuracy_at_configured_default": round(accuracy(rws, configured), 3),
                "scores": {r["id"]: sig(r["score"], 3) for r in scored}}

    held_before, held_after = top_scores(fm, held), top_scores(fm, held, held_en)
    count = lambda langs: {l: list(langs.values()).count(l) for l in sorted(set(langs.values()))}   # noqa: E731

    result = {
        "reranker": reranker,
        "tune_set": {"file": args.tune.name, "questions": len(tune),
                     "answerable": sum(g["answerable"] for g in tune), "languages": count(tune_lang)},
        "heldout_set": {"file": args.heldout.name, "questions": len(held),
                        "answerable": sum(g["answerable"] for g in held), "languages": count(held_lang),
                        "translated": sum(v is not None for v in held_en.values())},
        "live_translation_calls": live_used,
        "threshold": {
            "chosen_on_tune_set": t,
            "configured_default": configured,
            "in_sample_accuracy": round(accuracy(rows, t), 3),
            "leave_one_out_accuracy": round(leave_one_out(rows), 3),
            "bootstrap_threshold_5_95": [sig(lo), sig(hi)],
            "tune_errors": errors(tune_scores, t),
        },
        "heldout_abstention": {"before_translation": abstention(held_before),
                               "after_translation": abstention(held_after)},
        "retrieval": {
            args.tune.name: {"before_translation": retrieval_metrics(fm, tune, args.k),
                             "after_translation": retrieval_metrics(fm, tune, args.k, tune_en)},
            args.heldout.name: {"before_translation": retrieval_metrics(fm, held, args.k),
                                "after_translation": retrieval_metrics(fm, held, args.k, held_en)},
        },
        "heldout_translations": {g["id"]: held_en[g["id"]] for g in held},
    }

    th = result["threshold"]
    print(f"Reranker: {reranker}")
    print(f"Languages: {args.tune.name} {result['tune_set']['languages']}, "
          f"{args.heldout.name} {result['heldout_set']['languages']} "
          f"({result['heldout_set']['translated']} translated, {live_used} live call(s))")
    print(f"\nThreshold tuned on {args.tune.name} ({len(tune)} questions): {t}   (configured default: {configured})")
    print(f"  in-sample accuracy      {th['in_sample_accuracy']}")
    print(f"  leave-one-out accuracy  {th['leave_one_out_accuracy']}")
    print(f"  bootstrap 5-95% range   {th['bootstrap_threshold_5_95'][0]} - {th['bootstrap_threshold_5_95'][1]}")
    print(f"  errors: {th['tune_errors']}")
    for when, ab in result["heldout_abstention"].items():
        print(f"\nHeld-out abstention {when.replace('_', ' ')}, threshold fixed at {t}: {ab['accuracy_at_chosen']}")
        print(f"  errors: {ab['errors_at_chosen']}")
    print(f"\nRetrieval (answerable only, k={args.k}, LLM offline)")
    print(f"  {'set':<22}{'mode':<15}{'hit@' + str(args.k) + ' before':>13}{'after':>7}{'mrr before':>12}{'after':>7}")
    for name, both in result["retrieval"].items():
        for mode in MODES:
            b, a = both["before_translation"][mode], both["after_translation"][mode]
            print(f"  {name:<22}{mode:<15}{b[f'hit@{args.k}']:>13}{a[f'hit@{args.k}']:>7}{b['mrr']:>12}{a['mrr']:>7}")
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
