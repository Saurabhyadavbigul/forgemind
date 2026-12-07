"""LLM clients.

`OpenAICompatClient` talks to any OpenAI-compatible chat endpoint (Groq,
Gemini's OpenAI endpoint, OpenAI). One pooled `httpx.Client` is reused for
every call, which saves the TCP + TLS handshake (often 100-300 ms) per request.
Transient errors (429 / 5xx / timeouts) are retried with exponential backoff.

`OfflineLLM` is an extractive stand-in that needs no key or internet. It keeps
the whole pipeline runnable in CI and in demos without an API key.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Iterator, Protocol

import httpx

from forgemind.llm.pricing import cost_usd, estimate_tokens
from forgemind.retrieval.indexes import tokenize
from forgemind.schemas import Usage

log = logging.getLogger(__name__)

PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
}


@dataclass(slots=True)
class StreamEvent:
    token: str = ""
    usage: Usage | None = None     # set on the final event only


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: str                 # raw JSON text as the model produced it (may be invalid)


@dataclass(slots=True)
class ChatTurn:
    """One non-streamed assistant turn: text and/or tool calls (OpenAI chat format)."""
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)

    def message(self) -> dict:
        msg: dict = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [{"id": c.id, "type": "function",
                                  "function": {"name": c.name, "arguments": c.arguments}} for c in self.tool_calls]
        return msg


class LLM(Protocol):
    provider: str

    def stream(self, messages: list[dict], model: str, max_tokens: int = 600,
               temperature: float = 0.1) -> Iterator[StreamEvent]: ...


def _content_tokens(messages: list[dict]) -> int:
    return sum(estimate_tokens(m.get("content") or "") + estimate_tokens(json.dumps(m.get("tool_calls", "")))
               for m in messages)


def complete(llm: LLM, messages: list[dict], model: str, max_tokens: int = 600,
             temperature: float = 0.1) -> tuple[str, Usage]:
    parts: list[str] = []
    usage = Usage(model=model)
    for ev in llm.stream(messages, model, max_tokens, temperature):
        if ev.usage:
            usage = ev.usage
        else:
            parts.append(ev.token)
    return "".join(parts), usage


class LLMError(RuntimeError):
    pass


class QuotaExceeded(LLMError):
    """A daily quota (tokens or requests per day) is used up: retrying within minutes cannot help."""


_DAILY_LIMIT = re.compile(r"per day|\(TPD\)|\(RPD\)", re.I)


def is_daily_quota_error(text: str) -> bool:
    return bool(_DAILY_LIMIT.search(text))


class _Retryable(Exception):
    def __init__(self, msg: str, retry_after: float | None = None):
        super().__init__(msg)
        self.retry_after = retry_after


def _retry_after(resp: httpx.Response) -> float | None:
    try:
        return max(0.0, float(resp.headers["retry-after"]))
    except (KeyError, ValueError):
        return None


class OpenAICompatClient:
    RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}
    MAX_RETRY_WAIT_S = 30.0

    def __init__(self, provider: str, timeout_s: float = 30.0, max_retries: int = 4):
        if provider not in PROVIDERS:
            raise ValueError(f"Unknown provider {provider}; choose from {list(PROVIDERS)} or 'offline'")
        base_url, key_env = PROVIDERS[provider]
        key = os.environ.get(key_env)
        if not key:
            raise LLMError(f"{key_env} is not set. Add it to .env or use FM_LLM_PROVIDER=offline")
        self.provider = provider
        self.max_retries = max_retries
        self.http = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {key}"},
            timeout=httpx.Timeout(timeout_s, connect=10.0),
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
        )

    def stream(self, messages: list[dict], model: str, max_tokens: int = 600,
               temperature: float = 0.1) -> Iterator[StreamEvent]:
        body = {"model": model, "messages": messages, "max_tokens": max_tokens,
                "temperature": temperature, "stream": True}
        if self.provider == "openai":
            body["stream_options"] = {"include_usage": True}
        if "gpt-oss" in model:
            # reasoning models spend tokens on hidden reasoning first; keep it short and hidden
            body["reasoning_effort"] = "low"
            body["max_tokens"] = max(max_tokens, 1024)
            if self.provider == "groq":
                body["include_reasoning"] = False

        emitted = False
        for attempt in range(self.max_retries + 1):
            try:
                with self.http.stream("POST", "/chat/completions", json=body) as resp:
                    if resp.status_code == 429:
                        resp.read()
                        if is_daily_quota_error(resp.text):
                            raise QuotaExceeded(f"{self.provider} 429 daily quota: {resp.text[:300]}")
                    if resp.status_code in self.RETRY_STATUS and attempt < self.max_retries:
                        resp.read()
                        raise _Retryable(f"HTTP {resp.status_code}", _retry_after(resp))
                    if resp.status_code >= 400:
                        resp.read()
                        raise LLMError(f"{self.provider} {resp.status_code}: {resp.text[:300]}")
                    text_parts: list[str] = []
                    usage_raw = None
                    for line in resp.iter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        chunk = json.loads(data)
                        usage_raw = chunk.get("usage") or (chunk.get("x_groq") or {}).get("usage") or usage_raw
                        for choice in chunk.get("choices", []):
                            tok = (choice.get("delta") or {}).get("content")
                            if tok:
                                emitted = True
                                text_parts.append(tok)
                                yield StreamEvent(token=tok)
                    yield StreamEvent(usage=self._usage(model, messages, "".join(text_parts), usage_raw))
                    return
            except LLMError:
                raise
            except (_Retryable, httpx.TimeoutException, httpx.TransportError) as exc:
                # never retry after tokens were sent to the user: it would duplicate text
                if emitted or attempt >= self.max_retries:
                    raise LLMError(f"{self.provider} request failed: {exc}") from exc
                wait = getattr(exc, "retry_after", None)
                wait = min(wait if wait is not None else 0.5 * 2 ** attempt, self.MAX_RETRY_WAIT_S)
                log.warning("LLM call failed (%s), retrying in %.1fs", exc, wait)
                time.sleep(wait)
            except Exception as exc:  # bad JSON in the stream, unexpected payload, ...
                raise LLMError(f"{self.provider} returned an invalid response: {exc!r}") from exc

    def chat(self, messages: list[dict], model: str, tools: list[dict] | None = None, max_tokens: int = 800,
             temperature: float = 0.1) -> ChatTurn:
        """One non-streamed call, optionally with tools. One tool call per turn (parallel_tool_calls=false:
        gpt-oss on Groq does not support parallel calls). Same retry / quota handling as stream()."""
        body: dict = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        if tools:
            body.update(tools=tools, tool_choice="auto", parallel_tool_calls=False)
        if "gpt-oss" in model:
            body["reasoning_effort"] = "low"
            body["max_tokens"] = max(max_tokens, 1024)
            if self.provider == "groq":
                body["include_reasoning"] = False
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.http.post("/chat/completions", json=body)
                if resp.status_code == 429 and is_daily_quota_error(resp.text):
                    raise QuotaExceeded(f"{self.provider} 429 daily quota: {resp.text[:300]}")
                if resp.status_code in self.RETRY_STATUS and attempt < self.max_retries:
                    raise _Retryable(f"HTTP {resp.status_code}", _retry_after(resp))
                if resp.status_code >= 400:
                    raise LLMError(f"{self.provider} {resp.status_code}: {resp.text[:300]}")
                data = resp.json()
                msg = data["choices"][0]["message"]
                calls = [ToolCall(c.get("id") or f"call_{i}", c["function"]["name"], c["function"].get("arguments") or "{}")
                         for i, c in enumerate(msg.get("tool_calls") or [])]
                text = msg.get("content") or ""
                return ChatTurn(text, calls, self._usage(model, messages, text, data.get("usage")))
            except LLMError:
                raise
            except (_Retryable, httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt >= self.max_retries:
                    raise LLMError(f"{self.provider} request failed: {exc}") from exc
                wait = getattr(exc, "retry_after", None)
                wait = min(wait if wait is not None else 0.5 * 2 ** attempt, self.MAX_RETRY_WAIT_S)
                log.warning("LLM call failed (%s), retrying in %.1fs", exc, wait)
                time.sleep(wait)
            except Exception as exc:  # bad JSON, missing fields
                raise LLMError(f"{self.provider} returned an invalid response: {exc!r}") from exc
        raise LLMError(f"{self.provider} request failed")      # pragma: no cover

    @staticmethod
    def _usage(model: str, messages: list[dict], text: str, raw: dict | None) -> Usage:
        if raw:
            p, c = int(raw.get("prompt_tokens", 0)), int(raw.get("completion_tokens", 0))
        else:
            p = _content_tokens(messages)
            c = estimate_tokens(text)
        return Usage(model=model, prompt_tokens=p, completion_tokens=c, cost_usd=cost_usd(model, p, c))


# --------------------------------------------------------------------------- offline
_CTX_BLOCK = re.compile(r"^\[(\d+)\] \((.*?)\)\n(.*?)(?=\n\n\[\d+\] \(|\Z)", re.S | re.M)
_SENT = re.compile(r"(?<=[.!?])\s+")
_SYNONYMS = {
    "hot": "overheating temperature", "heating": "overheating", "shaking": "vibration",
    "noise": "noise vibration", "leak": "leakage seal", "leaking": "leakage seal",
    "slipping": "slippage", "crack": "crazing cracks", "cracks": "crazing",
    "trip": "overload relay trip", "tripping": "overload relay trip",
}


_OFFLINE_PROBLEM = re.compile(r"Problem: (.*?)(?:\n|$)(?:.*?English translation[^:]*: (.*?)(?:\n|$))?", re.S)


class OfflineLLM:
    """Deterministic extractive model: picks the context sentences that best match the question."""

    provider = "offline"
    MODEL = "offline-extractive"

    def stream(self, messages: list[dict], model: str, max_tokens: int = 600,
               temperature: float = 0.1) -> Iterator[StreamEvent]:
        system, user = messages[0]["content"], messages[-1]["content"]
        if system.startswith("Rewrite"):
            text = self._rewrite(user)
        elif system.startswith("You grade"):
            text = self._judge(user)
        else:
            text = self._answer(user)
        for word in re.findall(r"\S+\s*", text):
            yield StreamEvent(token=word)
        p = sum(estimate_tokens(m["content"]) for m in messages)
        yield StreamEvent(usage=Usage(model=self.MODEL, prompt_tokens=p, completion_tokens=estimate_tokens(text)))

    def chat(self, messages: list[dict], model: str, tools: list[dict] | None = None, max_tokens: int = 800,
             temperature: float = 0.1) -> ChatTurn:
        """Scripted stand-in for the agent, so the graph runs in CI without a key: search once with the
        problem text, then answer extractively from the numbered evidence. It never drafts work orders."""
        names = {t["function"]["name"] for t in tools or []}
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        if "search_manuals" in names and not tool_msgs:
            problem = _OFFLINE_PROBLEM.search(messages[-1].get("content") or "")
            query = (problem.group(2) or problem.group(1)).strip()[:300] if problem else "maintenance"
            turn = ChatTurn("", [ToolCall("offline_1", "search_manuals", json.dumps({"query": query, "k": 5}))])
        else:
            evidence = []
            for m in tool_msgs:
                try:
                    out = json.loads(m["content"]).get("output") or {}
                except (ValueError, AttributeError):
                    continue
                evidence += [f"[{p['n']}] ({p['citation']})\n{p['text']}" for p in out.get("passages", [])]
            question = messages[1].get("content", "") if len(messages) > 1 else ""
            turn = ChatTurn(self._answer("Context:\n" + "\n\n".join(evidence) + "\n\nQuestion: " + question))
        turn.usage = Usage(model=self.MODEL, prompt_tokens=_content_tokens(messages),
                           completion_tokens=estimate_tokens(turn.content or json.dumps(turn.message())))
        return turn

    @staticmethod
    def _rewrite(q: str) -> str:
        extra = [_SYNONYMS[t] for t in tokenize(q) if t in _SYNONYMS]
        return q if not extra else f"{q} {' '.join(extra)}"

    @staticmethod
    def _answer(user: str) -> str:
        ctx, _, question = user.rpartition("\n\nQuestion: ")
        q_terms = set(tokenize(OfflineLLM._rewrite(question)))
        scored = []
        for m in _CTX_BLOCK.finditer(ctx.removeprefix("Context:\n")):
            n, body = int(m.group(1)), m.group(3)
            body = body.split("\n", 1)[-1] if body.startswith("[") else body   # drop chunk header
            for pos, sent in enumerate(_SENT.split(" ".join(body.split()))):
                overlap = len(q_terms & set(tokenize(sent)))
                if overlap:
                    scored.append((overlap, -n, -pos, n, sent.strip()))
        if not scored:
            return "I could not find this in the available manuals."
        best = sorted(scored, reverse=True)[:5]
        best.sort(key=lambda x: (-x[1], -x[2]))          # restore document order
        lines = [f"{i}. {s} [{n}]" for i, (*_, n, s) in enumerate(best, start=1)]
        return "From the manuals (offline extractive mode):\n" + "\n".join(lines)

    @staticmethod
    def _judge(user: str) -> str:
        ctx, _, answer = user.partition("\n\nAnswer:\n")
        ctx_terms = set(tokenize(ctx))
        claims = [s for s in _SENT.split(re.sub(r"\[\d+\]", "", answer)) if len(tokenize(s)) >= 3]
        supported = sum(1 for s in claims
                        if len(set(tokenize(s)) & ctx_terms) / max(len(set(tokenize(s))), 1) >= 0.7)
        return json.dumps({"supported": supported, "total": len(claims)})


def build_llm(provider: str, timeout_s: float = 30.0) -> LLM:
    if provider == "auto":
        if os.environ.get("GROQ_API_KEY"):
            provider = "groq"
        else:
            log.warning("FM_LLM_PROVIDER=auto and GROQ_API_KEY is not set: using the offline extractive model")
            provider = "offline"
    if provider == "offline":
        return OfflineLLM()
    return OpenAICompatClient(provider, timeout_s)
