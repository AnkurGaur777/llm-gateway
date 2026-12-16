import time
from typing import Any

import httpx

from ..config import load_settings
from .base import ProviderError, ProviderResult, RateLimitError

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def _parse_retry_after(raw: str | None) -> float | None:
    if not raw:
        return None
    try:
        value = float(raw.strip())
    except ValueError:
        return None
    return value if value >= 0.0 else None


class GroqProvider:
    """Async OpenAI-compatible Groq chat client using httpx."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = GROQ_BASE_URL,
        timeout_s: float = 60.0,
        reasoning_effort_by_model: dict[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """Initialize the Groq provider from explicit args or gateway config."""
        if api_key is None:
            api_key = load_settings().groq_api_key
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.reasoning_effort_by_model = reasoning_effort_by_model or {}
        self.transport = transport

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ProviderResult:
        """Call Groq /chat/completions without streaming and return usage and latency."""
        if not self.api_key:
            raise ProviderError("GROQ_API_KEY is not configured")

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        effort = self.reasoning_effort_by_model.get(model)
        if effort:
            payload["reasoning_effort"] = effort

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        start = time.perf_counter()
        try:
            async with httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout_s,
                transport=self.transport,
            ) as client:
                response = await client.post(
                    "/chat/completions", json=payload, headers=headers
                )
                if response.status_code == 429:
                    retry_after = _parse_retry_after(
                        response.headers.get("Retry-After")
                    )
                    raise RateLimitError(
                        "Upstream provider rate limit exceeded",
                        retry_after_s=retry_after,
                    )
                response.raise_for_status()
                data = response.json()
        except RateLimitError:
            raise
        except httpx.HTTPStatusError as exc:
            raise ProviderError(
                f"Groq request failed: {exc}",
                status_code=exc.response.status_code,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"Groq request failed: {exc}", retryable=True) from exc
        except ValueError as exc:
            raise ProviderError(f"Groq invalid JSON: {exc}", retryable=False) from exc

        latency_ms = (time.perf_counter() - start) * 1000.0
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderError("Groq response missing choices")

        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if content is None:
            raise ProviderError("Groq response missing message content")

        usage = data.get("usage")
        if not isinstance(usage, dict):
            raise ProviderError("Groq response missing usage block")

        finish_reason = choices[0].get("finish_reason") or "stop"
        return ProviderResult(
            text=str(content),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_ms=latency_ms,
            finish_reason=str(finish_reason),
        )
