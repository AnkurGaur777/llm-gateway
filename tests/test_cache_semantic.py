import math
from pathlib import Path

import numpy as np
import pytest

from gateway.cache.semantic import SemanticCache
from gateway.providers.base import ProviderResult
from gateway.schemas import ChatMessage, ChatRequest


class FakeEmbedder:
    """Deterministic in-memory embedder returning configured unit vectors."""

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = {k: np.asarray(v, dtype=np.float32) for k, v in vectors.items()}

    def embed(self, text: str) -> np.ndarray:
        """Return preconfigured normalized vector for text."""
        vec = self.vectors[text]
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0.0 else vec


def _req(
    prompt: str,
    model: str = "openai/gpt-oss-120b",
    messages: list[ChatMessage] | None = None,
) -> ChatRequest:
    return ChatRequest(
        model=model,
        messages=messages or [ChatMessage(role="user", content=prompt)],
    )


def _ok(text: str = "Cached reply") -> ProviderResult:
    return ProviderResult(
        text=text,
        prompt_tokens=20,
        completion_tokens=8,
        latency_ms=10.0,
        finish_reason="stop",
    )


def test_semantic_cache_threshold_boundary(tmp_path: Path) -> None:
    """Verify semantic lookup hits at >= threshold and misses below threshold."""
    # cos(theta) = 0.78 -> [0.78, sqrt(1 - 0.78^2)]; 0.77 -> [0.77, sqrt(1 - 0.77^2)]
    embedder = FakeEmbedder(
        {
            "Where is my card?": [1.0, 0.0],
            "Card delivery status": [0.78, math.sqrt(1.0 - 0.78**2)],
            "Unrelated question": [0.77, math.sqrt(1.0 - 0.77**2)],
        }
    )
    cache = SemanticCache(
        db_path=tmp_path / "semantic.db",
        threshold=0.78,
        embedder=embedder,
    )
    cache.store(_req("Where is my card?"), _ok("Arriving soon"))

    hit = cache.lookup(_req("Card delivery status"))
    assert hit is not None
    assert hit.hit_type == "semantic"
    assert hit.text == "Arriving soon"
    assert hit.similarity == pytest.approx(0.78, abs=1e-5)

    assert cache.lookup(_req("Unrelated question")) is None


def test_semantic_cache_same_numbers_guard(tmp_path: Path) -> None:
    """Verify prompts with differing numbers never match despite identical vectors."""
    embedder = FakeEmbedder(
        {
            "I had $10": [1.0, 0.0],
            "I had $12": [1.0, 0.0],
            "Pay $1,200 now": [0.0, 1.0],
            "Pay 1200 today": [0.0, 1.0],
        }
    )
    cache = SemanticCache(
        db_path=tmp_path / "semantic.db",
        threshold=0.78,
        embedder=embedder,
    )
    cache.store(_req("I had $10"), _ok("Ten dollars"))
    cache.store(_req("Pay $1,200 now"), _ok("Twelve hundred"))

    assert cache.lookup(_req("I had $12")) is None
    hit = cache.lookup(_req("Pay 1200 today"))
    assert hit is not None
    assert hit.text == "Twelve hundred"


def test_semantic_cache_model_isolation_and_restart_persistence(tmp_path: Path) -> None:
    """Verify entries isolate by model and survive cache reload from SQLite."""
    db_path = tmp_path / "semantic.db"
    embedder = FakeEmbedder(
        {
            "Reset my PIN": [1.0, 0.0],
            "Change my PIN": [0.95, math.sqrt(1.0 - 0.95**2)],
        }
    )
    cache_a = SemanticCache(db_path=db_path, threshold=0.78, embedder=embedder)
    cache_a.store(_req("Reset my PIN", model="llama3.2:3b"), _ok("Use app settings"))

    assert cache_a.lookup(_req("Change my PIN", model="openai/gpt-oss-120b")) is None

    cache_b = SemanticCache(db_path=db_path, threshold=0.78, embedder=embedder)
    hit = cache_b.lookup(_req("Change my PIN", model="llama3.2:3b"))
    assert hit is not None
    assert hit.text == "Use app settings"


def test_semantic_cache_ignores_non_storable_and_multi_message_requests(
    tmp_path: Path,
) -> None:
    """Verify truncated, empty, and system/multi-turn requests are not stored or matched."""
    embedder = FakeEmbedder(
        {
            "hello": [1.0, 0.0],
            "hi there": [1.0, 0.0],
        }
    )
    cache = SemanticCache(db_path=tmp_path / "semantic.db", embedder=embedder)

    cache.store(_req("hello"), ProviderResult("cut", 5, 5, 5.0, finish_reason="length"))
    cache.store(_req("hello"), ProviderResult("  ", 5, 0, 5.0, finish_reason="stop"))
    cache.store(
        _req(
            "hello",
            messages=[
                ChatMessage(role="system", content="Be brief"),
                ChatMessage(role="user", content="hello"),
            ],
        ),
        _ok("ignored"),
    )

    assert cache.lookup(_req("hi there")) is None
    assert (
        cache.lookup(
            _req(
                "hi there",
                messages=[
                    ChatMessage(role="system", content="Be brief"),
                    ChatMessage(role="user", content="hi there"),
                ],
            )
        )
        is None
    )
