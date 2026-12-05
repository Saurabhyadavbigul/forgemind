"""The real-provider client, tested against a mock OpenAI-compatible server (no network)."""
import json

import httpx
import pytest

from forgemind.llm.client import LLMError, OpenAICompatClient, QuotaExceeded, complete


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


def test_gpt_oss_request_settings(monkeypatch):
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, content=_sse(["ok"]))

    complete(_client(monkeypatch, handler), [{"role": "user", "content": "hi"}], "openai/gpt-oss-20b", max_tokens=60)
    assert seen["reasoning_effort"] == "low" and seen["max_tokens"] == 1024 and seen["include_reasoning"] is False

    seen.clear()
    complete(_client(monkeypatch, handler), [{"role": "user", "content": "hi"}], "llama-x", max_tokens=60)
    assert "reasoning_effort" not in seen and "include_reasoning" not in seen and seen["max_tokens"] == 60


def test_retry_after_header_is_honoured(monkeypatch):
    calls, waits = {"n": 0}, []

    def handler(req):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, headers={"Retry-After": "2"})
        return httpx.Response(200, content=_sse(["ok"]))

    monkeypatch.setattr("time.sleep", waits.append)
    text, _ = complete(_client(monkeypatch, handler), [{"role": "user", "content": "hi"}], "m")
    assert text == "ok" and waits == [2.0, 2.0]


def test_bad_json_in_stream_becomes_llm_error(monkeypatch):
    def handler(req):
        return httpx.Response(200, content=b"data: {not json\n\n")

    with pytest.raises(LLMError, match="invalid response"):
        complete(_client(monkeypatch, handler), [{"role": "user", "content": "hi"}], "m")


def test_missing_key_gives_clear_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        OpenAICompatClient("groq")


def test_daily_quota_429_is_not_retried(monkeypatch):
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(429, json={"error": {"message": "Rate limit reached on tokens per day (TPD): "
                                                              "Limit 200000, Used 199592"}})

    with pytest.raises(QuotaExceeded, match="daily quota"):
        complete(_client(monkeypatch, handler), [{"role": "user", "content": "hi"}], "m")
    assert calls["n"] == 1
