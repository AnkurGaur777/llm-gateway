from pathlib import Path

from gateway.cache.exact import ExactCache
from gateway.providers.base import ProviderResult
from gateway.schemas import ChatMessage, ChatRequest


def _make_request(
    content: str = "  Where   is my CARD? ",
    model: str = "llama3.2:3b",
    temperature: float | None = None,
    max_tokens: int | None = 300,
) -> ChatRequest:
    return ChatRequest(
        model=model,
        messages=[ChatMessage(role="user", content=content)],
        temperature=temperature,
        max_tokens=max_tokens,
    )


def _ok_result(text: str = "It is on the way.") -> ProviderResult:
    return ProviderResult(
        text=text,
        prompt_tokens=15,
        completion_tokens=6,
        latency_ms=20.0,
        finish_reason="stop",
    )


def test_exact_cache_normalizes_text_and_temperature(tmp_path: Path) -> None:
    """Verify exact cache normalizes whitespace, casing, and None temperature."""
    cache = ExactCache(db_path=tmp_path / "exact.db")
    cache.store(_make_request("  Where   is my CARD? ", temperature=None), _ok_result())

    hit = cache.lookup(_make_request("where is my card?", temperature=0.0))
    assert hit is not None
    assert hit.hit_type == "exact"
    assert hit.text == "It is on the way."
    assert hit.prompt_tokens == 15
    assert hit.completion_tokens == 6

    assert cache.lookup(_make_request("where is my card?", model="other")) is None
    assert cache.lookup(_make_request("where is my card?", max_tokens=100)) is None


def test_exact_cache_skips_truncated_and_empty_results(tmp_path: Path) -> None:
    """Verify exact cache only stores stop results with non-empty text."""
    cache = ExactCache(db_path=tmp_path / "exact.db")
    req_trunc = _make_request("prompt one")
    req_empty = _make_request("prompt two")

    cache.store(
        req_trunc,
        ProviderResult("partial", 10, 10, 5.0, finish_reason="length"),
    )
    cache.store(
        req_empty,
        ProviderResult("   ", 10, 0, 5.0, finish_reason="stop"),
    )

    assert cache.lookup(req_trunc) is None
    assert cache.lookup(req_empty) is None


def test_exact_cache_ttl_and_max_entries_eviction(tmp_path: Path) -> None:
    """Verify TTL expiry and oldest-entry eviction at max_entries."""
    now = {"t": 100.0}
    cache = ExactCache(
        db_path=tmp_path / "exact.db",
        ttl_s=10.0,
        max_entries=2,
        clock=lambda: now["t"],
    )

    cache.store(_make_request("q1"), _ok_result("a1"))
    now["t"] = 101.0
    cache.store(_make_request("q2"), _ok_result("a2"))
    now["t"] = 102.0
    cache.store(_make_request("q3"), _ok_result("a3"))

    assert cache.lookup(_make_request("q1")) is None
    assert cache.lookup(_make_request("q2")) is not None
    assert cache.lookup(_make_request("q3")) is not None

    now["t"] = 112.0
    assert cache.lookup(_make_request("q2")) is None
