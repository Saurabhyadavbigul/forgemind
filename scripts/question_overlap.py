"""How much of each question's wording is copied from its gold chunk (a leakage check for golden sets).

    python scripts/question_overlap.py eval/golden_real.jsonl eval/golden_heldout.jsonl

Overlap = share of a question's content words that also appear in the chunk holding its evidence
(or, without an evidence string, the best-matching chunk under its labels). Words are lowercased and
lightly stemmed; English stopwords and Hinglish function words (hai, kya, ka, ...) are removed, so
Hinglish fillers do not count as misses. Baseline: the same measure against random chunks.
A high overlap means the questions reuse the manual's wording, which makes retrieval look easier
than it is for real users.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgemind.agent.cache import _stem            # noqa: E402
from forgemind.retrieval.indexes import _STOP       # noqa: E402

_WORD = re.compile(r"[a-z0-9]+")
HINGLISH_FUNCTION_WORDS = frozenset(
    "hai hain ho tha thi the kya ka ki ke ko se me mein pe par nahi na kar karo karein karwa karu rahe raha "
    "rahi gayi gaya aa aur ya to bhi hi ek kaise kyon kahan kitna koi dein sab apna isko isme kuch wala "
    "wali bas jaisi thoda thodi pehle lagta laga lagi lagwayein lagate hone jata ja jaa diya band fir agle "
    "saath sahab bol log rakh roughly ne ye lo pa sakte".split())


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def content(text: str) -> set[str]:
    return {_stem(w) for w in _WORD.findall(text.lower())
            if w not in _STOP and w not in HINGLISH_FUNCTION_WORDS and not w.isdigit() and len(w) > 1}


def overlap(question: str, chunk_text: str) -> float:
    q = content(question)
    return len(q & content(chunk_text)) / len(q) if q else 0.0


def gold_chunk(g: dict, chunks: list[dict]) -> dict | None:
    if g.get("evidence"):
        ev = norm(g["evidence"])
        hit = next((c for c in chunks if ev in norm(c["text"])), None)
        if hit:
            return hit
    cands = [c for c in chunks for lab in g["relevant"]
             if c["doc_id"] == lab["doc"] and lab["section"].lower() in c["section"].lower()]
    return max(cands, key=lambda c: overlap(g["question"], c["text"]), default=None)


def body(chunk: dict) -> str:
    """Chunk text without the "[title | section]" header line, so headings are not double counted."""
    return chunk["text"].split("\n", 1)[-1]


def report(path: Path, chunks: list[dict], seed: int = 0, n_random: int = 50) -> dict:
    golden = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(seed)
    gold, rand = [], []
    for g in golden:
        if not g["answerable"]:
            continue
        ch = gold_chunk(g, chunks)
        if ch is None:
            continue
        gold.append(overlap(g["question"], body(ch)))
        rand.append(statistics.mean(overlap(g["question"], body(c)) for c in rng.sample(chunks, n_random)))
    return {"file": path.name, "answerable": len(gold),
            "gold_overlap_mean": round(statistics.mean(gold), 3),
            "gold_overlap_median": round(statistics.median(gold), 3),
            "random_chunk_overlap_mean": round(statistics.mean(rand), 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("golden", nargs="+", type=Path)
    ap.add_argument("--chunks", type=Path, default=ROOT / "data" / "index" / "chunks.jsonl")
    args = ap.parse_args()
    chunks = [json.loads(l) for l in args.chunks.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"{'set':<24}{'answerable':>11}{'gold mean':>11}{'gold median':>13}{'random':>9}")
    for p in args.golden:
        r = report(p, chunks)
        print(f"{r['file']:<24}{r['answerable']:>11}{r['gold_overlap_mean']:>11.0%}"
              f"{r['gold_overlap_median']:>13.0%}{r['random_chunk_overlap_mean']:>9.0%}")


if __name__ == "__main__":
    main()
