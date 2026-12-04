"""The real-provider client, tested against a mock OpenAI-compatible server (no network)."""
import json

import httpx
import pytest

from forgemind.llm.client import LLMError, OpenAICompatClient, complete


def _sse(tokens, usage=None):
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': t}}]})}" for t in tokens]
    if usage:
        lines.append(f"data: {json.dumps({'choices': [], 'x_groq': {'usage': usage}})}")
    lines.append("data: [DONE]")
    return ("\n\n".join(lines) + "\n\n").encode()


def _client(monkeypatch, handler):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    c = OpenAICompatClient("groq", max_retries=2)
    c.http = httpx.Client(base_url="https://mock", transport=httpx.MockTransport(handler))
    return c


def test_stream_tokens_and_usage(monkeypatch):
    def handler(req):
        body = json.loads(req.content)
        assert body["stream"] and body["model"] == "llama-3.1-8b-instant"
        return httpx.Response(200, content=_sse(["Clean ", "the fan [1]."],
                                                {"prompt_tokens": 100, "completion_tokens": 20}))

    text, usage = complete(_client(monkeypatch, handler), [{"role": "user", "content": "hi"}], "llama-3.1-8b-instant")
    assert text == "Clean the fan [1]."
    assert (usage.prompt_tokens, usage.completion_tokens) == (100, 20) and usage.cost_usd > 0


def test_retries_on_429_then_succeeds(monkeypatch):
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"error": "rate limit"})
        return httpx.Response(200, content=_sse(["ok"]))

    monkeypatch.setattr("time.sleep", lambda s: None)
    text, usage = complete(_client(monkeypatch, handler), [{"role": "user", "content": "hi"}], "m")
    assert text == "ok" and calls["n"] == 2 and usage.completion_tokens >= 1   # estimated usage


def test_auth_error_is_not_retried(monkeypatch):
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(401, json={"error": "bad key"})

    with pytest.raises(LLMError, match="401"):
        complete(_client(monkeypatch, handler), [{"role": "user", "content": "hi"}], "m")
    assert calls["n"] == 1


def test_missing_key_gives_clear_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        OpenAICompatClient("groq")
