"""Check the LLM judge against a human: sample judged answers, mark them by hand, measure agreement.

    python scripts/judge_review.py                       # newest eval/reports/e2e_checkpoint*.jsonl -> eval/judge_review.md
    python scripts/judge_review.py --checkpoint eval/reports/e2e_checkpoint_golden_real.jsonl --n 20 --seed 7
    python scripts/judge_review.py --score               # after marking: judge-human agreement

The faithfulness judge (eval/run_eval.py) returns "supported claims / total claims" for each answer.
This tool samples N judged answers with a fixed seed and writes, for each one, the question, the
answer, the cited passages and the judge verdict, followed by a line

    Human (agree/disagree):

Write "agree" or "disagree" after the colon: agree if the verdict is right (every claim the judge
counted as supported is really backed by the passages, and the unsupported count is right too).
--score then reports the agreement rate, overall and split by verdict (all supported / not all).

Reads only the checkpoint and data/index/chunks.jsonl; no LLM call.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "eval" / "reports"
OUT = ROOT / "eval" / "judge_review.md"
HUMAN = "Human (agree/disagree):"
_ENTRY = re.compile(r"^## (J\d+) .*?\n(.*?)(?=^## J\d+ |\Z)", re.S | re.M)


def latest_checkpoint() -> Path:
    files = sorted(REPORTS.glob("e2e_checkpoint*.jsonl"), key=lambda p: p.stat().st_mtime)
    if not files:
        sys.exit(f"No checkpoint in {REPORTS}: run eval/run_eval.py first.")
    return files[-1]


def load_judged(path: Path) -> list[dict]:
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in recs if r.get("judge") and r["judge"].get("total")]


def passages(rec: dict, chunks: dict[str, dict], by_citation: dict[str, dict]) -> list[tuple[str, str]]:
    """(label, text) of every passage the judge saw (all retrieved citations); cited ones are marked.
    Text comes from the checkpoint; older checkpoints without it fall back to the index."""
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", rec["text"])}
    out = []
    for c in rec.get("citations", []):
        text = c.get("text")
        if not text:
            ch = chunks.get(c.get("chunk_id", "")) or by_citation.get(c["citation"])
            text = ch["text"] if ch else "(passage text not in this checkpoint or the current index)"
        mark = " (cited)" if c["n"] in cited else ""
        body = text.split("\n", 1)[-1] if text.startswith("[") else text     # drop the "[title | section]" header
        out.append((f"[{c['n']}] {c['citation']}{mark}", body))
    return out


def verdict(j: dict) -> str:
    s, t = j["supported"], j["total"]
    tag = "all claims supported" if s >= t else f"{t - s} claim(s) NOT supported"
    return f"{s}/{t} claims supported ({tag}), judge model `{j.get('model', '?')}`"


def write_review(ckpt: Path, n: int, seed: int, out: Path) -> int:
    sys.path.insert(0, str(ROOT))
    from forgemind.schemas import Chunk
    index = ROOT / "data" / "index" / "chunks.jsonl"          # only needed for checkpoints without passage text
    chunk_rows = ([json.loads(l) for l in index.read_text(encoding="utf-8").splitlines() if l.strip()]
                  if index.exists() else [])
    chunks = {c["chunk_id"]: c for c in chunk_rows}
    by_citation = {}
    for c in chunk_rows:
        try:
            by_citation.setdefault(Chunk(**c).citation(), c)
        except TypeError:
            pass
    judged = load_judged(ckpt)
    if not judged:
        sys.exit(f"{ckpt.name} has no judged answers.")
    sample = random.Random(seed).sample(judged, min(n, len(judged)))
    md = [f"# Judge review: {len(sample)} answers from `{ckpt.name}` (seed {seed})", "",
          "For each answer: is the judge's verdict right? Write `agree` or `disagree` after the colon,",
          "then run `python scripts/judge_review.py --score`.", ""]
    for i, r in enumerate(sample, 1):
        md += [f"## J{i:02d} `{r['id']}`", "", f"**Question:** {r['question']}", "", "**Answer:**", ""]
        md += ["> " + line if line else ">" for line in r["text"].splitlines()]
        md += ["", "**Passages given to the judge:**", ""]
        for cite, text in passages(r, chunks, by_citation):
            md += [f"- {cite}", "", "  > " + re.sub(r"\s+", " ", text).strip()[:1200], ""]
        md += [f"**Judge:** {verdict(r['judge'])}", "", HUMAN, ""]
    out.write_text("\n".join(md), encoding="utf-8")
    return len(sample)


def parse_marks(text: str) -> list[dict]:
    rows = []
    for jid, block in _ENTRY.findall(text):
        jm = re.search(r"\*\*Judge:\*\* (\d+)/(\d+)", block)
        hm = re.search(re.escape(HUMAN) + r"[ \t]*([^\n]*)", block)
        mark = (hm.group(1).strip().lower() if hm else "")
        mark = "agree" if mark.startswith("agree") else "disagree" if mark.startswith("disagree") else None
        rows.append({"id": jid, "all_supported": bool(jm and int(jm.group(1)) >= int(jm.group(2))), "mark": mark})
    return rows


def score(path: Path) -> dict:
    rows = parse_marks(path.read_text(encoding="utf-8"))
    marked = [r for r in rows if r["mark"]]

    def rate(rs: list[dict]) -> float | None:
        return round(sum(r["mark"] == "agree" for r in rs) / len(rs), 3) if rs else None

    return {"entries": len(rows), "marked": len(marked), "unmarked": len(rows) - len(marked),
            "agreement": rate(marked),
            "agreement_when_judge_says_all_supported": rate([r for r in marked if r["all_supported"]]),
            "agreement_when_judge_flags_unsupported": rate([r for r in marked if not r["all_supported"]]),
            "disagreed": [r["id"] for r in marked if r["mark"] == "disagree"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, help="default: newest eval/reports/e2e_checkpoint*.jsonl")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--score", action="store_true", help="read the marked review file and report agreement")
    args = ap.parse_args()
    if args.score:
        r = score(args.out)
        print(json.dumps(r, indent=2))
        if r["unmarked"]:
            print(f"note: {r['unmarked']} entr{'y' if r['unmarked'] == 1 else 'ies'} not marked yet")
        return
    ckpt = args.checkpoint or latest_checkpoint()
    n = write_review(ckpt, args.n, args.seed, args.out)
    print(f"wrote {args.out} ({n} answers from {ckpt.name})")


if __name__ == "__main__":
    main()
