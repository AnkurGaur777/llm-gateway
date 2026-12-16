from dataclasses import dataclass
from typing import Protocol


class ProviderError(Exception):
    """Raised when an upstream model provider fails."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        retryable: bool | None = None,
    ) -> None:
        """Initialize provider error with optional HTTP status and retryability."""
        super().__init__(message)
        self.status_code = status_code
        if retryable is not None:
            self.retryable = retryable
        elif status_code is not None:
            self.retryable = status_code == 429 or 500 <= status_code < 600
        else:
            self.retryable = True


class RateLimitError(Exception):
    """Raised when an upstream model provider returns HTTP 429."""

    def __init__(self, message: str, retry_after_s: float | None = None) -> None:
        """Initialize rate-limit error with optional Retry-After seconds."""
        super().__init__(message)
        self.retry_after_s = retry_after_s


@dataclass(frozen=True)
class ProviderResult:
    """Normalized response returned by a chat provider."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    finish_reason: str = "stop"


class Provider(Protocol):
    """Async chat provider protocol."""

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ProviderResult:
        """Send chat messages and return text, token counts, and latency."""
        ...
