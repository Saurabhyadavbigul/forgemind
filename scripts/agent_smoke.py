"""Live smoke test of the v2 agent with a hard cap on LLM calls (default 40).

    python scripts/agent_smoke.py                    # live: Groq via .env, at most 40 LLM calls
    python scripts/agent_smoke.py --max-live 20
    python scripts/agent_smoke.py --offline          # same flow with the offline stand-in (no calls)

Every LLM call (agent turns, translations, the v1 fallback) goes through a counter. A new session starts
only if its worst case still fits in the budget, so the total can never exceed --max-live.
Sessions, work orders and the report go to eval/reports/agent_smoke/ (git-ignored), never data/.
Drafted work orders are REJECTED by "smoke test" so nothing stays pending.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# (problem, scripted reply if the agent asks a clarifying question). Written for this smoke test;
# not taken from any golden or test set.
PROBLEMS = [
    ("Cooling water pump makes a crackling noise and discharge pressure dropped since yesterday. "
     "Please create a work order.", "The cooling water pump in the pump house."),
    ("Conveyor drive motor trips on overload after about 20 minutes of running. What should I check?",
     "The belt conveyor drive motor in raw material handling."),
    ("compressor ka air pressure baar baar gir raha hai, leak kaise dhoondhein?",
     "Plant compressed air system, main header."),
    ("The pump is noisy.", "Cooling water pump in the pump house; the noise started after the strainer was replaced."),
    ("Before replacing a motor bearing, which lockout steps are needed? Make a work order.",
     "A 75 kW conveyor drive motor."),
    ("How do I change the oil in a car engine?", "My own car."),
]
WORST_CASE_PER_SESSION = 8        # 5 agent LLM calls + up to 3 in the v1 fallback (translate, rewrite, answer)


class Counter:
    """Wraps an LLM; counts every call and refuses calls past the cap."""

    def __init__(self, llm, cap: int):
        self.llm, self.cap, self.n = llm, cap, 0
        self.provider = llm.provider

    def _take(self) -> None:
        from forgemind.llm.client import LLMError
        if self.n >= self.cap:
            raise LLMError(f"smoke budget of {self.cap} LLM calls used up")
        self.n += 1

    def chat(self, *a, **k):
        self._take()
        return self.llm.chat(*a, **k)

    def stream(self, *a, **k):
        self._take()
        yield from self.llm.stream(*a, **k)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-live", type=int, default=40)
    ap.add_argument("--offline", action="store_true", help="use the offline stand-in LLM (no API calls)")
    ap.add_argument("--delay", type=float, default=3.0, help="seconds between sessions (rate limits)")
    args = ap.parse_args()
    if args.offline:
        os.environ.update({"FM_SKIP_DOTENV": "1", "FM_LLM_PROVIDER": "offline"})

    from forgemind.agent.pipeline import ForgeMind
    from forgemind.agent_graph import AgentService
    from forgemind.config import get_settings
    from forgemind.tools import WorkOrderStore

    out_dir = ROOT / "eval" / "reports" / "agent_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    s = replace(get_settings(), cache_enabled=False, translation_cache=None)
    fm = ForgeMind.from_settings(s, track=False)
    if fm.llm.provider == "offline" and not args.offline:
        sys.exit("No live LLM configured (FM_LLM_PROVIDER / GROQ_API_KEY). Use --offline for a dry run.")
    counter = Counter(fm.llm, args.max_live)
    fm.llm = counter                                   # v1 fallback and translations are counted too
    if fm.translator is not None and not args.offline:   # offline: the translator must still see OfflineLLM
        fm.translator.llm = counter
    stamp = time.strftime("%Y%m%d-%H%M%S")
    svc = AgentService(fm, db_path=out_dir / f"sessions_{stamp}.sqlite",
                       store=WorkOrderStore(out_dir / f"work_orders_{stamp}.sqlite"), in_memory=False)
    print(f"provider={counter.provider} agent model={svc.runtime.model} budget={args.max_live} LLM calls")

    rows = []
    try:
        for i, (problem, reply) in enumerate(PROBLEMS, 1):
            if counter.n + WORST_CASE_PER_SESSION > args.max_live:
                print(f"stop: session {i} could exceed the budget ({counter.n} used)")
                break
            before, t0 = counter.n, time.perf_counter()
            v = svc.start(problem)
            if v["status"] == "awaiting_clarification":
                print(f"  [{i}] asks: {v['question']}")
                v = svc.reply(v["session_id"], reply)
            if v["status"] == "awaiting_decision":
                v = svc.decide(v["session_id"], False, "smoke test")
            row = {"i": i, "problem": problem, "status": v["status"], "stop_reason": v["stop_reason"],
                   "fallback": v["fallback"], "language": v["language"], "llm_calls_counted": counter.n - before,
                   "usage": v["usage"], "tools": [(t["tool"], t["ok"], t["error"]) for t in v["tool_trace"]],
                   "work_order": (v["work_order"] or {}).get("id"),
                   "lockout_required": (v["work_order"] or {}).get("lockout_required"),
                   "warnings": v["warnings"], "dropped": v["dropped"], "answer": v["answer"],
                   "citations": [c["citation"] for c in v["citations"]], "seconds": round(time.perf_counter() - t0, 1)}
            rows.append(row)
            print(f"[{i}] {row['stop_reason']}  calls={row['llm_calls_counted']}  tools={[t[0] for t in row['tools']]}"
                  f"  dropped={len(row['dropped'])}  {row['seconds']}s")
            if args.delay and not args.offline:
                time.sleep(args.delay)
    finally:
        svc.close()
    report = {"run_at": time.strftime("%Y-%m-%d %H:%M"), "provider": counter.provider, "agent_model": svc.runtime.model,
              "budget": args.max_live, "llm_calls_total": counter.n, "sessions": rows}
    path = out_dir / f"agent_smoke_{stamp}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"total LLM calls: {counter.n} / {args.max_live}; report: {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
