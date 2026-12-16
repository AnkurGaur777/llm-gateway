import asyncio
import json

import httpx
import pytest

from gateway.providers.base import ProviderError, RateLimitError
from gateway.providers.groq import GroqProvider


def test_groq_provider_normal_response() -> None:
    """Verify GroqProvider sends OpenAI payload, reasoning_effort, and parses usage."""
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-123",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "42"},
                        "finish_reason": "length",
                    }
                ],
                "usage": {
                    "prompt_tokens": 18,
                    "completion_tokens": 35,
                    "total_tokens": 53,
                },
            },
        )

    provider = GroqProvider(
        api_key="test-groq-key",
        reasoning_effort_by_model={"openai/gpt-oss-120b": "low"},
        transport=httpx.MockTransport(handler),
    )

    result = asyncio.run(
        provider.chat(
            model="openai/gpt-oss-120b",
            messages=[{"role": "user", "content": "What is 6 * 7?"}],
            temperature=0.2,
            max_tokens=128,
        )
    )

    assert captured["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert captured["auth"] == "Bearer test-groq-key"
    assert captured["body"]["stream"] is False
    assert captured["body"]["reasoning_effort"] == "low"
    assert result.text == "42"
    assert result.prompt_tokens == 18
    assert result.completion_tokens == 35
    assert result.finish_reason == "length"
    assert result.latency_ms >= 0.0


def test_groq_provider_omits_reasoning_effort_when_unconfigured() -> None:
    """Verify reasoning_effort is omitted for models that do not configure it."""
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2},
            },
        )

    provider = GroqProvider(
        api_key="test-groq-key",
        reasoning_effort_by_model={"openai/gpt-oss-120b": "low"},
        transport=httpx.MockTransport(handler),
    )
    asyncio.run(
        provider.chat(
            model="other-model",
            messages=[{"role": "user", "content": "hi"}],
        )
    )

    assert "reasoning_effort" not in captured["body"]


def test_groq_provider_429_raises_rate_limit_error() -> None:
    """Verify HTTP 429 raises RateLimitError carrying Retry-After seconds."""
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "12"},
            json={"error": {"message": "Rate limit reached"}},
        )

    provider = GroqProvider(
        api_key="test-groq-key",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(RateLimitError) as exc_info:
        asyncio.run(
            provider.chat(
                model="openai/gpt-oss-120b",
                messages=[{"role": "user", "content": "hi"}],
            )
        )

    assert exc_info.value.retry_after_s == 12.0


def test_groq_provider_500_raises_provider_error() -> None:
    """Verify HTTP 500 errors map to ProviderError."""
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "internal server error"})

    provider = GroqProvider(
        api_key="test-groq-key",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(ProviderError):
        asyncio.run(
            provider.chat(
                model="openai/gpt-oss-120b",
                messages=[{"role": "user", "content": "hi"}],
            )
        )
