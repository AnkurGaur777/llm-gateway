import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from gateway.app import create_app
from gateway.auth import hash_api_key
from gateway.cache.exact import ExactCache
from gateway.config import (
    BreakerConfig,
    CacheConfig,
    KeyLimitConfig,
    KeysConfig,
    ModelConfig,
    ReliabilityConfig,
    RetryConfig,
    RouterConfig,
    Settings,
    load_settings,
)
from gateway.limits import RateLimiter, TokenBucket
from gateway.providers.base import ProviderResult


class FakeClock:
    """Deterministic monotonic/UTC clock for rate-limit and rollover tests."""

    def __init__(self, start_s: float) -> None:
        self._now = float(start_s)

    def now(self) -> float:
        """Return current fake timestamp in seconds."""
        return self._now

    def advance(self, seconds: float) -> None:
        """Advance fake timestamp forward by seconds."""
        self._now += float(seconds)


class FakeProvider:
    """In-memory provider recording calls without network access."""

    def __init__(self, prompt_tokens: int = 1000, completion_tokens: int = 500) -> None:
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.calls: list[str] = []

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ProviderResult:
        """Return deterministic canned completion."""
        self.calls.append(model)
        return ProviderResult(
            text=f"Reply from {model}",
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            latency_ms=15.0,
        )


def _make_settings(
    tmp_path: Path,
    keys_cfg: KeysConfig,
    cache_enabled: bool = False,
) -> Settings:
    root = Path(__file__).resolve().parent.parent
    return Settings(
        root_dir=root,
        ollama_base_url="http://localhost:11434",
        groq_base_url="https://api.groq.com/openai/v1",
        groq_timeout_s=60.0,
        default_local_model="llama3.2:3b",
        request_timeout_s=10.0,
        db_path=tmp_path / "gateway.db",
        pricing_path=root / "configs" / "pricing.yaml",
        api_keys=frozenset({"key-alpha-secret", "key-beta-secret"}),
        models={
            "llama3.2:3b": ModelConfig(provider="ollama", route="local"),
            "openai/gpt-oss-120b": ModelConfig(provider="groq", route="hosted"),
        },
        cache=CacheConfig(
            enabled=cache_enabled,
            exact_enabled=True,
            semantic_enabled=False,
            exact_db_path=tmp_path / "cache_exact.db",
            semantic_db_path=tmp_path / "cache_semantic.db",
        ),
        router=RouterConfig(active="always_local", local_model="llama3.2:3b"),
        reliability=ReliabilityConfig(
            retry=RetryConfig(max_attempts=1),
            breaker=BreakerConfig(failure_threshold=5),
        ),
        keys=keys_cfg,
    )


def test_token_bucket_burst_refill_and_key_isolation() -> None:
    """Verify burst pass, Retry-After rounding, fake-time refill, and key isolation."""
    clock = FakeClock(1000.0)
    bucket = TokenBucket(rpm=30, clock=clock.now)  # 0.5 tokens/sec

    for expected_rem in range(29, -1, -1):
        allowed, rem, retry_s = bucket.consume()
        assert allowed is True
        assert rem == expected_rem
        assert retry_s == 0

    allowed, rem, retry_s = bucket.consume()
    assert allowed is False
    assert rem == 0
    assert retry_s == 2

    clock.advance(1.0)  # +0.5 tokens; still 0.5 short -> ceil(1.0) = 1s
    allowed, rem, retry_s = bucket.consume()
    assert allowed is False
    assert retry_s == 1

    clock.advance(1.0)  # reaches 1.0 token
    allowed, rem, retry_s = bucket.consume()
    assert allowed is True
    assert rem == 0

    limiter = RateLimiter(clock=clock.now)
    assert limiter.consume("key_a", 1)[0] is True
    assert limiter.consume("key_a", 1)[0] is False
    assert limiter.consume("key_b", 1)[0] is True


def test_rate_limit_counts_cache_hits_and_ignores_auth_failures(
    tmp_path: Path,
) -> None:
    """Verify rate limiting runs before cache, adds headers, and ignores 401s."""
    clock = FakeClock(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc).timestamp())
    keys_cfg = KeysConfig(
        default=KeyLimitConfig(rpm=3, daily_budget_usd=5.0, on_budget_exceeded="reject")
    )
    settings = _make_settings(tmp_path, keys_cfg=keys_cfg, cache_enabled=True)
    exact = ExactCache(db_path=tmp_path / "cache_exact.db", ttl_s=86400.0, max_entries=50)
    provider = FakeProvider()
    app = create_app(settings=settings, provider=provider, exact_cache=exact, clock=clock.now)

    payload = {"model": "llama3.2:3b", "messages": [{"role": "user", "content": "hi"}]}
    alpha = {"Authorization": "Bearer key-alpha-secret"}
    beta = {"Authorization": "Bearer key-beta-secret"}

    with TestClient(app) as client:
        assert client.post("/v1/chat/completions", json=payload, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.post("/v1/chat/completions", json=payload, headers={"Authorization": "Bearer wrong"}).status_code == 401

        r1 = client.post("/v1/chat/completions", json=payload, headers=alpha)
        assert r1.status_code == 200
        assert r1.headers["X-RateLimit-Limit"] == "3"
        assert r1.headers["X-RateLimit-Remaining"] == "2"

        r2 = client.post("/v1/chat/completions", json=payload, headers=alpha)
        assert r2.status_code == 200
        assert r2.json()["cache_status"] == "exact_hit"
        assert r2.headers["X-RateLimit-Remaining"] == "1"

        r3 = client.post("/v1/chat/completions", json=payload, headers=alpha)
        assert r3.status_code == 200
        assert r3.headers["X-RateLimit-Remaining"] == "0"

        r4 = client.post("/v1/chat/completions", json=payload, headers=alpha)
        assert r4.status_code == 429
        assert r4.json()["error"]["type"] == "rate_limit_exceeded"
        assert r4.headers["Retry-After"] == "20"
        assert r4.headers["X-RateLimit-Limit"] == "3"
        assert r4.headers["X-RateLimit-Remaining"] == "0"

        # Independent key still has full burst.
        rb = client.post("/v1/chat/completions", json=payload, headers=beta)
        assert rb.status_code == 200
        assert rb.headers["X-RateLimit-Remaining"] == "2"

        clock.advance(20.0)
        r5 = client.post("/v1/chat/completions", json=payload, headers=alpha)
        assert r5.status_code == 200


def test_budget_reject_blocks_hosted_but_allows_cache_and_local(
    tmp_path: Path,
) -> None:
    """Verify over-budget reject returns 429 for hosted while serving cache and local."""
    # 1000 prompt ($0.15/1M) + 500 completion ($0.60/1M) = 0.00045 USD
    ts = datetime(2026, 12, 16, 23, 59, 45, tzinfo=timezone.utc).timestamp()
    clock = FakeClock(ts)
    keys_cfg = KeysConfig(
        default=KeyLimitConfig(rpm=60, daily_budget_usd=0.0004, on_budget_exceeded="reject")
    )
    settings = _make_settings(tmp_path, keys_cfg=keys_cfg, cache_enabled=True)
    exact = ExactCache(db_path=tmp_path / "cache_exact.db", ttl_s=86400.0, max_entries=50)
    provider = FakeProvider(prompt_tokens=1000, completion_tokens=500)
    app = create_app(settings=settings, provider=provider, exact_cache=exact, clock=clock.now)
    headers = {"Authorization": "Bearer key-alpha-secret"}

    hosted_q1 = {"model": "openai/gpt-oss-120b", "messages": [{"role": "user", "content": "q1"}]}
    hosted_q2 = {"model": "openai/gpt-oss-120b", "messages": [{"role": "user", "content": "q2"}]}
    local_q = {"model": "llama3.2:3b", "messages": [{"role": "user", "content": "q3"}]}

    with TestClient(app) as client:
        first = client.post("/v1/chat/completions", json=hosted_q1, headers=headers)
        assert first.status_code == 200
        assert first.json()["cost_usd"] == pytest.approx(0.00045)

        blocked = client.post("/v1/chat/completions", json=hosted_q2, headers=headers)
        assert blocked.status_code == 429
        body = blocked.json()
        assert body["error"]["type"] == "budget_exceeded"
        assert body["error"]["spent_usd"] == pytest.approx(0.00045)
        assert body["error"]["budget_usd"] == pytest.approx(0.0004)
        assert blocked.headers["Retry-After"] == "15"

        cached = client.post("/v1/chat/completions", json=hosted_q1, headers=headers)
        assert cached.status_code == 200
        assert cached.json()["route"] == "cache"

        local = client.post("/v1/chat/completions", json=local_q, headers=headers)
        assert local.status_code == 200
        assert local.json()["route"] == "local"


def test_budget_local_downgrade_not_cached(tmp_path: Path) -> None:
    """Verify over-budget local mode downgrades to local, sets headers, and skips cache."""
    clock = FakeClock(datetime(2026, 12, 16, 10, 0, 0, tzinfo=timezone.utc).timestamp())
    keys_cfg = KeysConfig(
        default=KeyLimitConfig(rpm=60, daily_budget_usd=0.0004, on_budget_exceeded="local")
    )
    settings = _make_settings(tmp_path, keys_cfg=keys_cfg, cache_enabled=True)
    exact = ExactCache(db_path=tmp_path / "cache_exact.db", ttl_s=86400.0, max_entries=50)
    provider = FakeProvider(prompt_tokens=1000, completion_tokens=500)
    app = create_app(settings=settings, provider=provider, exact_cache=exact, clock=clock.now)
    headers = {"Authorization": "Bearer key-alpha-secret"}

    q1 = {"model": "openai/gpt-oss-120b", "messages": [{"role": "user", "content": "spend budget"}]}
    q2 = {"model": "openai/gpt-oss-120b", "messages": [{"role": "user", "content": "must downgrade"}]}

    with TestClient(app) as client:
        assert client.post("/v1/chat/completions", json=q1, headers=headers).status_code == 200

        dg1 = client.post("/v1/chat/completions", json=q2, headers=headers)
        assert dg1.status_code == 200
        assert dg1.headers["X-Budget-Downgrade"] == "true"
        assert dg1.json()["route"] == "budget_downgrade"
        assert dg1.json()["routed_to"] == "llama3.2:3b"
        assert dg1.json()["cost_usd"] == 0.0

        dg2 = client.post("/v1/chat/completions", json=q2, headers=headers)
        assert dg2.status_code == 200
        assert dg2.json()["cache_status"] == "miss"
        assert dg2.json()["route"] == "budget_downgrade"


def test_utc_midnight_rollover_and_restart_persistence(tmp_path: Path) -> None:
    """Verify rejection/spend persist across restart and reset at UTC midnight."""
    clock = FakeClock(datetime(2026, 12, 16, 23, 59, 50, tzinfo=timezone.utc).timestamp())
    keys_cfg = KeysConfig(
        default=KeyLimitConfig(rpm=60, daily_budget_usd=0.0004, on_budget_exceeded="reject")
    )
    settings = _make_settings(tmp_path, keys_cfg=keys_cfg)
    provider = FakeProvider(prompt_tokens=1000, completion_tokens=500)
    headers = {"Authorization": "Bearer key-alpha-secret"}
    q_hosted = {"model": "openai/gpt-oss-120b", "messages": [{"role": "user", "content": "hi"}]}

    app1 = create_app(settings=settings, provider=provider, clock=clock.now)
    with TestClient(app1) as client:
        assert client.post("/v1/chat/completions", json=q_hosted, headers=headers).status_code == 200
        assert client.post("/v1/chat/completions", json=q_hosted, headers=headers).status_code == 429

    # Simulate restart before midnight: SQLite restores spend and rejected_today.
    app2 = create_app(settings=settings, provider=provider, clock=clock.now)
    with TestClient(app2) as client:
        usage_before = client.get("/v1/usage", headers=headers).json()
        assert usage_before["spent_today_usd"] == pytest.approx(0.00045)
        assert usage_before["rejected_today"] == 1
        assert usage_before["requests_today"] == 2
        assert usage_before["resets_at"] == "2026-12-17T00:00:00+00:00"

        # Advance past 00:00 UTC midnight.
        clock.advance(15.0)
        usage_after = client.get("/v1/usage", headers=headers).json()
        assert usage_after["spent_today_usd"] == 0.0
        assert usage_after["rejected_today"] == 0
        assert usage_after["requests_today"] == 0
        assert usage_after["resets_at"] == "2026-12-18T00:00:00+00:00"

        assert client.post("/v1/chat/completions", json=q_hosted, headers=headers).status_code == 200


def test_usage_stats_by_key_and_raw_keys_never_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify /v1/usage, /stats by_key, config hashing, and zero raw-key leakage."""
    clock = FakeClock(datetime(2026, 12, 16, 15, 0, 0, tzinfo=timezone.utc).timestamp())
    alpha_id = hash_api_key("key-alpha-secret")
    keys_cfg = KeysConfig(
        default=KeyLimitConfig(rpm=10, daily_budget_usd=1.0, on_budget_exceeded="reject"),
        overrides={
            alpha_id: KeyLimitConfig(rpm=5, daily_budget_usd=0.0004, on_budget_exceeded="local")
        },
    )
    settings = _make_settings(tmp_path, keys_cfg=keys_cfg, cache_enabled=True)
    exact = ExactCache(db_path=tmp_path / "cache_exact.db", ttl_s=86400.0, max_entries=50)
    provider = FakeProvider(prompt_tokens=1000, completion_tokens=500)
    app = create_app(settings=settings, provider=provider, exact_cache=exact, clock=clock.now)

    alpha = {"Authorization": "Bearer key-alpha-secret"}
    beta = {"Authorization": "Bearer key-beta-secret"}
    q1 = {"model": "openai/gpt-oss-120b", "messages": [{"role": "user", "content": "one"}]}
    q2 = {"model": "openai/gpt-oss-120b", "messages": [{"role": "user", "content": "two"}]}

    with caplog.at_level(logging.INFO, logger="gateway"):
        with TestClient(app) as client:
            assert client.get("/v1/usage").status_code == 401
            assert client.post("/v1/chat/completions", json=q1, headers=alpha).status_code == 200
            assert client.post("/v1/chat/completions", json=q1, headers=alpha).status_code == 200
            assert client.post("/v1/chat/completions", json=q2, headers=alpha).status_code == 200
            assert client.post("/v1/chat/completions", json=q1, headers=beta).status_code == 200

            u_alpha = client.get("/v1/usage", headers=alpha).json()
            u_beta = client.get("/v1/usage", headers=beta).json()
            stats = client.get("/stats", headers=alpha).json()

    assert u_alpha["api_key_id"] == alpha_id
    assert u_alpha["rpm_limit"] == 5
    assert u_alpha["tokens_remaining"] == 2
    assert u_alpha["requests_today"] == 3
    assert u_alpha["cache_hits_today"] == 1
    assert u_alpha["downgrades_today"] == 1
    assert u_alpha["rejected_today"] == 0
    assert u_alpha["spent_today_usd"] == pytest.approx(0.00045)
    assert u_alpha["remaining_usd"] == 0.0

    assert u_beta["rpm_limit"] == 10
    assert u_beta["requests_today"] == 1
    assert u_beta["cache_hits_today"] == 1
    assert u_beta["spent_today_usd"] == 0.0

    assert alpha_id in stats["by_key"]
    assert stats["by_key"][alpha_id]["downgrades"] == 1
    assert stats["by_key"][alpha_id]["cache_hits"] == 1

    log_dump = "\n".join(
        f"{rec.getMessage()} {getattr(rec, 'fields', '')}" for rec in caplog.records
    )
    assert "key-alpha-secret" not in log_dump
    assert "key-beta-secret" not in log_dump
    assert "key-alpha-secret" not in str(u_alpha)
    assert "key-alpha-secret" not in str(stats)
    assert "key-beta-secret" not in str(stats)

    with sqlite3.connect(settings.db_path) as conn:
        indexes = {
            row[1]
            for row in conn.execute("PRAGMA index_list(request_logs)").fetchall()
        }
    assert "idx_request_logs_key_ts" in indexes

    loaded = load_settings()
    dev_id = hash_api_key("dev-key-change-me")
    assert dev_id in loaded.keys.overrides
    assert "dev-key-change-me" not in loaded.keys.overrides
