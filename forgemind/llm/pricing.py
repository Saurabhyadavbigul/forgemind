"""Token prices in USD per 1M tokens (input, output).

These are placeholders for cost tracking. Check your provider's pricing page
and update them, or override with FM_PRICE_<MODEL>=in,out in .env
(model name upper-cased, non-alphanumerics replaced by "_").
"""
from __future__ import annotations

import os
import re

PRICES: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-20b": (0.17, 0.36),
    "openai/gpt-oss-120b": (0.33, 0.71),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "gemini-2.0-flash": (0.10, 0.40),
    "gpt-4o-mini": (0.15, 0.60),
    "offline-extractive": (0.0, 0.0),
}


def price_for(model: str) -> tuple[float, float]:
    env_key = "FM_PRICE_" + re.sub(r"[^A-Z0-9]", "_", model.upper())
    if env_key in os.environ:
        a, b = os.environ[env_key].split(",")
        return float(a), float(b)
    return PRICES.get(model, (0.0, 0.0))


def cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    p_in, p_out = price_for(model)
    return (prompt_tokens * p_in + completion_tokens * p_out) / 1_000_000


def estimate_tokens(text: str) -> int:
    """~4 characters per token for English; used when a provider omits usage."""
    return max(1, len(text) // 4)
