from dataclasses import dataclass
from typing import Literal, Protocol

from ..providers.base import ProviderResult
from ..schemas import ChatRequest


@dataclass(frozen=True)
class CacheHit:
    """Cached completion returned on an exact or semantic cache hit."""

    text: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    hit_type: Literal["exact", "semantic"]
    similarity: float | None = None
    matched_prompt: str | None = None
    routed_to: str | None = None


class Cache(Protocol):
    """Protocol for gateway response caches."""

    def lookup(self, request: ChatRequest) -> CacheHit | None:
        """Look up a cached response for a chat request."""
        ...

    def store(
        self,
        request: ChatRequest,
        result: ProviderResult,
        routed_to: str | None = None,
    ) -> None:
        """Persist a completed response in the cache."""
        ...


def is_storable(result: ProviderResult) -> bool:
    """Return True only when result finished cleanly with non-empty text."""
    return result.finish_reason == "stop" and bool(result.text.strip())
