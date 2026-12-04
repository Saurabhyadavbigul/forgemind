"""Model router: send each query to the cheapest model that can handle it.

A rule-based classifier (microseconds, zero cost) is used instead of an LLM
classifier: an extra LLM call to save an LLM call usually costs more than it saves.
Its decisions are logged, so the rules can later be replaced by a small trained
classifier using real traffic.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_COMPLEX = re.compile(
    r"\b(why|root cause|compare|difference|versus|vs\.?|explain|analy[sz]e|diagnos\w*|"
    r"trade-?off|plan|procedure|step[- ]by[- ]step|multiple|both|several)\b", re.I)


@dataclass(slots=True)
class Route:
    tier: str        # "small" | "large"
    reason: str


def route_query(query: str, has_image: bool = False) -> Route:
    words = len(query.split())
    if has_image:
        return Route("large", "image / defect query: defect context needs careful reasoning")
    if _COMPLEX.search(query):
        return Route("large", "reasoning keyword")
    if words > 30 or query.count("?") > 1:
        return Route("large", "long or multi-part question")
    return Route("small", "short factual lookup")
