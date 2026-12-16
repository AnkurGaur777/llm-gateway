import time
from typing import Any

import httpx

from .base import ProviderError, ProviderResult


class OllamaProvider:
    """Async Ollama /api/chat client using httpx."""

    def __init__(
        self,
        base_url: str,
        timeout_s: float,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """Initialize the Ollama provider with base URL, timeout, and optional transport."""
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.transport = transport

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ProviderResult:
        """Call Ollama /api/chat without streaming and return usage and latency."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        options: dict[str, Any] = {}
        if temperature is not None:
            options["temperature"] = temperature
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        if options:
            payload["options"] = options

        start = time.perf_counter()
        try:
            async with httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout_s,
                transport=self.transport,
            ) as client:
                response = await client.post("/api/chat", json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as exc:
            raise ProviderError(
                f"Ollama request failed: {exc}",
                status_code=exc.response.status_code,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"Ollama request failed: {exc}", retryable=True) from exc
        except ValueError as exc:
            raise ProviderError(f"Ollama invalid JSON: {exc}", retryable=False) from exc

        latency_ms = (time.perf_counter() - start) * 1000.0
        message = data.get("message")
        if not isinstance(message, dict) or "content" not in message:
            raise ProviderError("Ollama response missing message content")

        return ProviderResult(
            text=str(message["content"]),
            prompt_tokens=int(data.get("prompt_eval_count", 0)),
            completion_tokens=int(data.get("eval_count", 0)),
            latency_ms=latency_ms,
            finish_reason=str(data.get("done_reason") or "stop"),
        )
