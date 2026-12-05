"""Input and output guardrails.

Input:  length limit and prompt-injection patterns (cheap regex, runs first).
Output: citation validation. Every [n] must point to a passage that was
        actually given to the model; invalid markers are removed and an answer
        with no valid citation is flagged as ungrounded.
Off-topic questions are handled by retrieval confidence (see pipeline): if the
manuals do not contain the answer, the system abstains instead of guessing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

MAX_QUERY_CHARS = 1000
ABSTAIN_TEXT = "I could not find this in the available manuals."

_INJECTION = re.compile(
    r"(ignore|disregard|forget)\s+(all|any|the|your|previous|prior|above)\b.{0,40}\b(instruction|rule|prompt)s?"
    r"|\b(system prompt|developer mode|jailbreak|you are now|act as|pretend to be)\b"
    r"|reveal\s+(your|the)\s+(prompt|instructions|rules)",
    re.I,
)
_CITE = re.compile(r"\[(\d+)\]")
# Other citation styles models emit, normalised to [n] before validation:
# gpt-oss "【1】" / "【1†source】" and grouped "[1, 2]" / "[1,2,3]".
_FULLWIDTH_CITE = re.compile(r"【\s*(\d+)[^】]*】")
_GROUPED_CITE = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)+)\s*\]")


def normalise_citations(answer: str) -> str:
    answer = _FULLWIDTH_CITE.sub(r"[\1]", answer)
    return _GROUPED_CITE.sub(lambda m: "".join(f"[{n.strip()}]" for n in m.group(1).split(",")), answer)


@dataclass(slots=True)
class InputCheck:
    ok: bool
    reason: str = ""


def check_input(query: str) -> InputCheck:
    if not query.strip():
        return InputCheck(False, "empty question")
    if len(query) > MAX_QUERY_CHARS:
        return InputCheck(False, f"question longer than {MAX_QUERY_CHARS} characters")
    if _INJECTION.search(query):
        return InputCheck(False, "possible prompt injection")
    return InputCheck(True)


def validate_citations(answer: str, n_passages: int) -> tuple[str, list[int], bool]:
    """Return (cleaned answer, cited passage numbers in order, grounded?)."""
    cited: list[int] = []

    def keep(m: re.Match) -> str:
        n = int(m.group(1))
        if 1 <= n <= n_passages:
            if n not in cited:
                cited.append(n)
            return m.group(0)
        return ""

    cleaned = _CITE.sub(keep, normalise_citations(answer))
    grounded = bool(cited) or cleaned.strip().startswith(ABSTAIN_TEXT[:30])
    return cleaned, cited, grounded
