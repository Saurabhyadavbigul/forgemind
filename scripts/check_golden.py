"""Verify a golden set against the built index, and optionally write a spot-check file.

    python scripts/check_golden.py eval/golden_real.jsonl
    python scripts/check_golden.py eval/golden_real.jsonl --review eval/golden_real_review.md --n 10

For every answerable question and every "relevant" label it checks that
  1. some chunk of that doc has a section containing the label (the same rule the
     evaluation uses to score a hit), and
  2. if the question has an "evidence" string, it appears in one of those chunks
     (whitespace and case ignored), i.e. the answer really sits under that section.
Exit code 1 if any label fails.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgemind.config import get_settings  # noqa: E402


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("golden", type=Path)
    ap.add_argument("--index", type=Path, default=None, help="index folder (default: FM_INDEX_DIR)")
    ap.add_argument("--review", type=Path, help="write N random answerable questions with their section text")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    index = args.index or get_settings().index_dir
    chunks = [json.loads(line) for line in (index / "chunks.jsonl").open(encoding="utf-8")]
    golden = [json.loads(line) for line in args.golden.read_text(encoding="utf-8").splitlines() if line.strip()]

    def matching(label: dict) -> list[dict]:
        return [c for c in chunks if c["doc_id"] == label["doc"] and label["section"].lower() in c["section"].lower()]

    failures = 0
    for g in golden:
        if not g["answerable"]:
            continue
        hits = [c for lab in g["relevant"] for c in matching(lab)]
        problems = [f"no chunk for {lab['doc']} / '{lab['section']}'" for lab in g["relevant"] if not matching(lab)]
        if g.get("evidence") and not any(norm(g["evidence"]) in norm(c["text"]) for c in hits):
            problems.append(f"evidence not found under the labelled section(s): {g['evidence']!r}")
        status = "OK  " if not problems else "FAIL"
        failures += bool(problems)
        print(f"{status} {g['id']:5s} {len(hits):3d} chunks  {g['question'][:70]}")
        for p in problems:
            print(f"       -> {p}")

    n_ans = sum(g["answerable"] for g in golden)
    print(f"\n{len(golden)} questions: {n_ans} answerable, {len(golden) - n_ans} unanswerable; "
          f"{failures} label problem(s)")

    if args.review:
        random.seed(args.seed)
        picks = random.sample([g for g in golden if g["answerable"]], min(args.n, n_ans))
        out = ["# Golden set spot-check", "",
               f"{len(picks)} random answerable questions from `{args.golden.as_posix()}` with the labelled "
               "section text (from `data/index/chunks.jsonl`). Check that the answer is really in the text.", ""]
        for g in picks:
            out += [f"## {g['id']}: {g['question']}", ""]
            for lab in g["relevant"]:
                cs = matching(lab)
                best = next((c for c in cs if g.get("evidence") and norm(g["evidence"]) in norm(c["text"])), cs[0] if cs else None)
                out.append(f"**Label:** `{lab['doc']}` / section contains \"{lab['section']}\"")
                if best:
                    body = best["text"].split("\n", 1)[-1]
                    out += [f"**Chunk:** `{best['chunk_id']}`, p.{best['page']}, section \"{best['section']}\"", "",
                            "> " + body[:900] + ("..." if len(body) > 900 else ""), ""]
            if g.get("evidence"):
                out += [f"**Expected answer contains:** \"{g['evidence']}\"", ""]
            out += ["- [ ] label correct", ""]
        args.review.write_text("\n".join(out), encoding="utf-8")
        print(f"Wrote {args.review}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
