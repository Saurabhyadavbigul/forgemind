"""Profile where the time goes, stage by stage.

    python scripts/profile_latency.py                    # 5 sample queries, p50 per stage
    python scripts/profile_latency.py --no-llm           # skip the LLM calls (retrieval only)
    python scripts/profile_latency.py --out before.json  # also save the p50 table as JSON

Loads ForgeMind once (with metrics tracking off) and times each stage separately:
embed_query, dense search, BM25 search, cross-encoder rerank, the rewrite LLM call,
the answer LLM call, and the full pipeline (`ask`, cache off).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgemind.agent.pipeline import ForgeMind          # noqa: E402
from forgemind.llm import prompts                      # noqa: E402
from forgemind.llm.client import LLMError, complete    # noqa: E402
from forgemind.retrieval.retriever import rrf_fuse     # noqa: E402

QUERIES = [
    "Conveyor motor is overheating, what should I check?",
    "Pump sounds like gravel is going through it",
    "Who is allowed to remove a lockout lock?",
    "Dark streaks of slag particles along the rolling direction",
    "What is the capital of France?",
]


def ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000


def profile(fm: ForgeMind, use_llm: bool) -> tuple[dict[str, list[float]], int]:
    s, kb, r = fm.s, fm.retriever.kb, fm.retriever
    n_rerank = getattr(r, "rerank_candidates", None) or r.candidates
    times: dict[str, list[float]] = {}

    def add(stage: str, value: float) -> None:
        times.setdefault(stage, []).append(value)

    for q in QUERIES:
        t = time.perf_counter()
        qvec = fm.embedder.embed_query(q)
        add("embed_query", ms(t))

        t = time.perf_counter()
        d_idx, _ = kb.dense.search(qvec, r.candidates)
        add("dense_search", ms(t))

        t = time.perf_counter()
        s_idx, _ = kb.bm25.search(q, r.candidates)
        add("bm25_search", ms(t))

        ids = [i for i, _ in rrf_fuse([d_idx.tolist(), s_idx.tolist()], r.rrf_k)][:n_rerank]
        if r.reranker is not None:
            t = time.perf_counter()
            r.reranker.score(q, [kb.chunks[i].text for i in ids])
            add(f"rerank ({len(ids)} cands)", ms(t))

        if use_llm:
            try:
                t = time.perf_counter()
                complete(fm.llm, prompts.rewrite_messages(q), fm.model_for("small"), 60, 0.0)
                add("rewrite_llm", ms(t))
                items = r.retrieve(q).items
                t = time.perf_counter()
                complete(fm.llm, prompts.answer_messages(q, items), fm.model_for("small"), s.max_answer_tokens)
                add("generation_llm", ms(t))
            except LLMError as exc:
                print(f"  LLM call failed for {q!r}: {exc}")

        t = time.perf_counter()
        ans = fm.ask(q, use_cache=False)
        add("total (ask, no cache)", ms(t))
        print(f"  {ans.route:8s} {ms(t):8.0f} ms  {q}")
    return times, n_rerank


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="skip rewrite / generation LLM calls")
    ap.add_argument("--out", type=Path, help="save the p50 table as JSON")
    args = ap.parse_args()

    t = time.perf_counter()
    fm = ForgeMind.from_settings(track=False)
    print(f"Loaded in {ms(t):.0f} ms · embedder {fm.embedder.name} · "
          f"reranker {getattr(fm.retriever.reranker, 'name', 'none')} · llm {fm.llm.provider}\n")
    times, _ = profile(fm, use_llm=not args.no_llm and fm.llm.provider != "offline")

    p50 = {k: round(statistics.median(v), 1) for k, v in times.items()}
    print(f"\n{'stage':28s} {'p50 ms':>10s} {'max ms':>10s}")
    print("-" * 50)
    for k, v in times.items():
        print(f"{k:28s} {p50[k]:10.1f} {max(v):10.1f}")
    if args.out:
        args.out.write_text(json.dumps(p50, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
