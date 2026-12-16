import asyncio

import pytest

from gateway.providers.base import ProviderError, ProviderResult, RateLimitError
from gateway.reliability import (
    CircuitBreaker,
    CircuitOpenError,
    ProviderUnavailableError,
    ResilientProvider,
    RetryPolicy,
)


class _ScriptedProvider:
    def __init__(self, outcomes: list[ProviderResult | Exception]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[str] = []

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ProviderResult:
        self.calls.append(model)
        item = self.outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _ok(text: str = "ok") -> ProviderResult:
    return ProviderResult(text=text, prompt_tokens=10, completion_tokens=5, latency_ms=10.0)


def test_retry_on_503_then_success_with_fixed_jitter() -> None:
    """Verify 503 triggers retry with deterministic full-jitter backoff and succeeds."""
    sleeps: list[float] = []
    provider = _ScriptedProvider(
        [
            ProviderError("unavailable", status_code=503),
            ProviderError("bad gateway", status_code=502),
            _ok("recovered"),
        ]
    )
    policy = RetryPolicy(
        max_attempts=3,
        base_delay_s=0.5,
        max_delay_s=8.0,
        jitter=True,
        sleeper=sleeps.append,
        rng=lambda: 0.5,
    )
    resilient = ResilientProvider(provider=provider, retry_policy=policy)

    res = asyncio.run(
        resilient.chat_resilient("openai/gpt-oss-120b", [{"role": "user", "content": "hi"}])
    )

    assert res.result.text == "recovered"
    assert res.attempts == 3
    assert sleeps == [0.25, 0.5]
    assert resilient.retries_by_model["openai/gpt-oss-120b"] == 2


def test_no_retry_on_400() -> None:
    """Verify HTTP 400 fails immediately without retrying or counting breaker failures."""
    sleeps: list[float] = []
    provider = _ScriptedProvider([ProviderError("bad request", status_code=400)])
    resilient = ResilientProvider(
        provider=provider,
        retry_policy=RetryPolicy(max_attempts=3, sleeper=sleeps.append),
        breaker_factory=lambda: CircuitBreaker(failure_threshold=1),
    )

    with pytest.raises(ProviderUnavailableError) as exc_info:
        asyncio.run(
            resilient.chat_resilient("openai/gpt-oss-120b", [{"role": "user", "content": "hi"}])
        )

    assert exc_info.value.attempts == 1
    assert sleeps == []
    assert resilient.get_breaker("openai/gpt-oss-120b").state == "closed"


def test_retry_after_honoured_and_capped() -> None:
    """Verify Retry-After <= cap sleeps exact delay and > cap stops immediately."""
    sleeps: list[float] = []
    provider_honour = _ScriptedProvider(
        [RateLimitError("slow down", retry_after_s=12.0), _ok("done")]
    )
    policy = RetryPolicy(
        max_attempts=3, max_retry_after_s=20.0, sleeper=sleeps.append
    )
    resilient = ResilientProvider(provider=provider_honour, retry_policy=policy)

    res = asyncio.run(
        resilient.chat_resilient("openai/gpt-oss-120b", [{"role": "user", "content": "hi"}])
    )
    assert res.attempts == 2
    assert sleeps == [12.0]

    sleeps_capped: list[float] = []
    provider_capped = _ScriptedProvider(
        [RateLimitError("slow down", retry_after_s=25.0), _ok("never called")]
    )
    resilient_capped = ResilientProvider(
        provider=provider_capped,
        retry_policy=RetryPolicy(
            max_attempts=3, max_retry_after_s=20.0, sleeper=sleeps_capped.append
        ),
    )
    with pytest.raises(ProviderUnavailableError) as exc_info:
        asyncio.run(
            resilient_capped.chat_resilient(
                "openai/gpt-oss-120b", [{"role": "user", "content": "hi"}]
            )
        )
    assert exc_info.value.attempts == 1
    assert sleeps_capped == []


def test_circuit_breaker_open_fail_fast_half_open_and_isolation() -> None:
    """Verify breaker opening, fail-fast rejection, half-open transitions, and isolation."""
    now = {"t": 100.0}
    provider = _ScriptedProvider(
        [
            ProviderError("down", status_code=503),
            ProviderError("down", status_code=503),
            # half-open probe #1 fails -> reopens
            ProviderError("still down", status_code=503),
            # half-open probe #2 succeeds -> closes
            _ok("back up"),
            # separate model works even while first was open
            _ok("local ok"),
        ]
    )
    resilient = ResilientProvider(
        provider=provider,
        retry_policy=RetryPolicy(max_attempts=1),
        breaker_factory=lambda: CircuitBreaker(
            failure_threshold=2,
            window_s=30.0,
            cooldown_s=20.0,
            half_open_max_calls=1,
            clock=lambda: now["t"],
        ),
    )

    for _ in range(2):
        with pytest.raises(ProviderUnavailableError) as exc_info:
            asyncio.run(
                resilient.chat_resilient(
                    "openai/gpt-oss-120b", [{"role": "user", "content": "hi"}]
                )
            )
        assert not exc_info.value.circuit_open

    breaker = resilient.get_breaker("openai/gpt-oss-120b")
    assert breaker.state == "open"

    # Fail fast while open without touching provider.
    calls_before = len(provider.calls)
    with pytest.raises(ProviderUnavailableError) as exc_info:
        asyncio.run(
            resilient.chat_resilient(
                "openai/gpt-oss-120b", [{"role": "user", "content": "hi"}]
            )
        )
    assert exc_info.value.circuit_open is True
    assert exc_info.value.attempts == 0
    assert isinstance(exc_info.value.cause, CircuitOpenError)
    assert len(provider.calls) == calls_before
    assert breaker.fail_fast_rejections == 1

    # Advance past cooldown -> half_open; probe fails -> immediately reopens.
    now["t"] = 121.0
    assert breaker.state == "half_open"
    with pytest.raises(ProviderUnavailableError):
        asyncio.run(
            resilient.chat_resilient(
                "openai/gpt-oss-120b", [{"role": "user", "content": "hi"}]
            )
        )
    assert breaker.state == "open"

    # Advance past second cooldown -> half_open; probe succeeds -> closes.
    now["t"] = 142.0
    assert breaker.state == "half_open"
    ok_res = asyncio.run(
        resilient.chat_resilient(
            "openai/gpt-oss-120b", [{"role": "user", "content": "hi"}]
        )
    )
    assert ok_res.result.text == "back up"
    assert breaker.state == "closed"

    # Different model uses its own isolated breaker.
    local_res = asyncio.run(
        resilient.chat_resilient("llama3.2:3b", [{"role": "user", "content": "hi"}])
    )
    assert local_res.result.text == "local ok"
    assert resilient.get_breaker("llama3.2:3b").state == "closed"
