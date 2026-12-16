import math
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from gateway.app import create_app
from gateway.auth import hash_api_key
from gateway.cache.semantic import SemanticCache
from gateway.config import (
    BreakerConfig,
    CacheConfig,
    ModelConfig,
    ReliabilityConfig,
    RetryConfig,
    RouterConfig,
    Settings,
)
from gateway.providers.base import ProviderError, ProviderResult, RateLimitError
from gateway.store import RequestLog, RequestStore


class FakeProvider:
    """In-memory fake chat provider for testing without network calls."""

    def __init__(
        self,
        result: ProviderResult | None = None,
        error: Exception | None = None,
    ) -> None:
        self.result = result or ProviderResult(
            text="Hello from local model",
            prompt_tokens=12,
            completion_tokens=5,
            latency_ms=42.5,
        )
        self.error = error
        self.calls: list[str] = []
        self.temperatures: list[float | None] = []

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ProviderResult:
        """Record model name and return a canned result or raise configured error."""
        self.calls.append(model)
        self.temperatures.append(temperature)
        if self.error is not None:
            raise self.error
        return self.result


def _make_settings(
    tmp_path: Path,
    cache_enabled: bool = False,
    router_active: str = "rule",
    router_model_path: Path | None = None,
    fallbacks: dict[str, str] | None = None,
    max_attempts: int = 1,
    failure_threshold: int = 5,
    fallback_on_rate_limit: bool = True,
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
        api_keys=frozenset({"test-secret-key"}),
        groq_api_key="test-groq-key",
        models={
            "llama3.2:3b": ModelConfig(provider="ollama", route="local"),
            "llama3.1:8b": ModelConfig(provider="ollama", route="local"),
            "openai/gpt-oss-120b": ModelConfig(
                provider="groq", route="hosted", reasoning_effort="low"
            ),
        },
        cache=CacheConfig(
            enabled=cache_enabled,
            exact_enabled=True,
            semantic_enabled=True,
            exact_db_path=tmp_path / "cache_exact.db",
            semantic_db_path=tmp_path / "cache_semantic.db",
            ttl_s=86400.0,
            max_entries=100,
            semantic_threshold=0.78,
        ),
        router=RouterConfig(
            active=router_active,
            local_model="llama3.2:3b",
            hosted_model="openai/gpt-oss-120b",
            model_path=router_model_path or (tmp_path / "router_model.joblib"),
        ),
        reliability=ReliabilityConfig(
            fallback_on_rate_limit=fallback_on_rate_limit,
            retry=RetryConfig(
                max_attempts=max_attempts,
                base_delay_s=0.1,
                max_delay_s=1.0,
                jitter=False,
                max_retry_after_s=20.0,
            ),
            breaker=BreakerConfig(
                failure_threshold=failure_threshold,
                window_s=30.0,
                cooldown_s=20.0,
                half_open_max_calls=1,
            ),
            fallbacks=fallbacks or {},
        ),
    )


class FakeRouter:
    """Deterministic fake router keyed by substring check."""

    def __init__(self, hosted_keyword: str = "math") -> None:
        self.hosted_keyword = hosted_keyword

    def route(self, prompt: str) -> tuple[str, str]:
        """Return hosted when keyword appears, otherwise local."""
        if self.hosted_keyword in prompt.lower():
            return "hosted", "fake_hosted"
        return "local", "fake_local"


class _AppFakeEmbedder:
    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = {k: np.asarray(v, dtype=np.float32) for k, v in vectors.items()}

    def embed(self, text: str) -> np.ndarray:
        vec = self.vectors[text]
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0.0 else vec


def test_health_endpoint(tmp_path: Path) -> None:
    """Verify GET /health returns ok status and X-Request-ID header."""
    app = create_app(settings=_make_settings(tmp_path), provider=FakeProvider())
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
    assert resp.headers.get("X-Request-ID")


def test_chat_completions_requires_auth(tmp_path: Path) -> None:
    """Verify POST /v1/chat/completions rejects unauthorized requests with 401."""
    app = create_app(settings=_make_settings(tmp_path), provider=FakeProvider())
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi"}]},
        )
    assert resp.status_code == 401


def test_chat_completions_success_and_sqlite_log(tmp_path: Path) -> None:
    """Verify chat completion response, custom headers, and SQLite audit logging."""
    settings = _make_settings(tmp_path)
    app = create_app(settings=settings, provider=FakeProvider())

    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer test-secret-key"},
            json={
                "model": "llama3.2:3b",
                "messages": [{"role": "user", "content": "Where is my card?"}],
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["model"] == "llama3.2:3b"
    assert body["choices"][0]["message"]["content"] == "Hello from local model"
    assert body["usage"] == {
        "prompt_tokens": 12,
        "completion_tokens": 5,
        "total_tokens": 17,
    }
    assert body["cost_usd"] == 0.0
    assert body["route"] == "local"
    assert body["cache_status"] == "miss"
    assert body["request_id"] == resp.headers["X-Request-ID"]
    assert resp.headers["X-Cost-USD"] == "0.000000"
    assert resp.headers["X-Route"] == "local"
    assert resp.headers["X-Cache-Status"] == "miss"

    with sqlite3.connect(settings.db_path) as conn:
        rows = conn.execute(
            "SELECT request_id, api_key_id, model, route, cache_status, "
            "prompt_tokens, completion_tokens, cost_usd, status FROM request_logs"
        ).fetchall()

    assert len(rows) == 1
    row = rows[0]
    assert row[0] == body["request_id"]
    assert row[1] == hash_api_key("test-secret-key")
    assert row[2:] == ("llama3.2:3b", "local", "miss", 12, 5, 0.0, 200)


def test_chat_completions_routes_by_model_name(tmp_path: Path) -> None:
    """Verify local and hosted models route to their configured providers and labels."""
    settings = _make_settings(tmp_path)
    ollama_fake = FakeProvider(
        result=ProviderResult(
            text="local answer", prompt_tokens=10, completion_tokens=4, latency_ms=15.0
        )
    )
    groq_fake = FakeProvider(
        result=ProviderResult(
            text="hosted answer",
            prompt_tokens=100,
            completion_tokens=50,
            latency_ms=80.0,
            finish_reason="length",
        )
    )
    app = create_app(
        settings=settings,
        providers={"ollama": ollama_fake, "groq": groq_fake},
    )

    with TestClient(app) as client:
        local_resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer test-secret-key"},
            json={
                "model": "llama3.2:3b",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        hosted_resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer test-secret-key"},
            json={
                "model": "openai/gpt-oss-120b",
                "messages": [{"role": "user", "content": "solve 2+2"}],
            },
        )

    assert local_resp.status_code == 200
    assert local_resp.json()["route"] == "local"
    assert local_resp.headers["X-Route"] == "local"
    assert ollama_fake.calls == ["llama3.2:3b"]

    assert hosted_resp.status_code == 200
    hosted_body = hosted_resp.json()
    assert hosted_body["route"] == "hosted"
    assert hosted_body["choices"][0]["finish_reason"] == "length"
    assert hosted_resp.headers["X-Route"] == "hosted"
    expected_cost = (100 * 0.15 + 50 * 0.60) / 1_000_000.0
    assert hosted_body["cost_usd"] == pytest.approx(expected_cost)
    assert groq_fake.calls == ["openai/gpt-oss-120b"]


def test_explicit_llama31_8b_routes_to_ollama(tmp_path: Path) -> None:
    """Verify explicit request for llama3.1:8b routes to Ollama as local."""
    settings = _make_settings(tmp_path)
    ollama_fake = FakeProvider(
        result=ProviderResult("8b reply", 10, 5, 25.0, "stop")
    )
    groq_fake = FakeProvider()
    app = create_app(
        settings=settings,
        providers={"ollama": ollama_fake, "groq": groq_fake},
    )

    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer test-secret-key"},
            json={
                "model": "llama3.1:8b",
                "messages": [{"role": "user", "content": "Where is my card?"}],
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert ollama_fake.calls == ["llama3.1:8b"]
    assert groq_fake.calls == []
    assert body["route"] == "local"
    assert body["routed_to"] == "llama3.1:8b"
    assert body["cost_usd"] == 0.0


def test_chat_completions_unknown_model_returns_400(tmp_path: Path) -> None:
    """Verify unknown model names return 400 listing allowed models."""
    app = create_app(settings=_make_settings(tmp_path), provider=FakeProvider())
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer test-secret-key"},
            json={
                "model": "does-not-exist",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )

    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert "llama3.2:3b" in detail
    assert "openai/gpt-oss-120b" in detail


def test_chat_completions_rate_limit_returns_429_with_retry_after(
    tmp_path: Path,
) -> None:
    """Verify RateLimitError maps to HTTP 429 with Retry-After header passed through."""
    settings = _make_settings(tmp_path)
    limited = FakeProvider(
        error=RateLimitError("Upstream rate limit", retry_after_s=7.0)
    )
    app = create_app(
        settings=settings,
        providers={"ollama": FakeProvider(), "groq": limited},
    )

    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer test-secret-key"},
            json={
                "model": "openai/gpt-oss-120b",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )

    assert resp.status_code == 429
    assert resp.headers["Retry-After"] == "7"
    assert resp.headers["X-Route"] == "hosted"

    with sqlite3.connect(settings.db_path) as conn:
        rows = conn.execute("SELECT status, route FROM request_logs").fetchall()
    assert rows == [(429, "hosted")]


def test_chat_completions_provider_error_returns_502(tmp_path: Path) -> None:
    """Verify upstream provider errors return 502 and log the failed request."""
    settings = _make_settings(tmp_path)
    failing = FakeProvider(error=ProviderError("connection refused"))
    app = create_app(settings=settings, provider=failing)

    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer test-secret-key"},
            json={"messages": [{"role": "user", "content": "Hello"}]},
        )

    assert resp.status_code == 502
    assert "Upstream provider error" in resp.json()["detail"]
    assert resp.headers["X-Request-ID"]

    with sqlite3.connect(settings.db_path) as conn:
        rows = conn.execute("SELECT status, cost_usd FROM request_logs").fetchall()
    assert rows == [(502, 0.0)]


def test_chat_completions_exact_semantic_bypass_and_stats(tmp_path: Path) -> None:
    """Verify exact hit, semantic hit, X-Cache-Bypass, and GET /stats totals."""
    settings = _make_settings(tmp_path, cache_enabled=True)
    hosted_provider = FakeProvider(
        result=ProviderResult(
            text="Card arrives in 5 days.",
            prompt_tokens=1000,
            completion_tokens=500,
            latency_ms=40.0,
            finish_reason="stop",
        )
    )
    embedder = _AppFakeEmbedder(
        {
            "When will my card arrive?": [1.0, 0.0],
            "How soon does my card get here?": [0.90, math.sqrt(1.0 - 0.90**2)],
            "Bypassed prompt": [0.0, 1.0],
        }
    )
    semantic = SemanticCache(
        db_path=settings.cache.semantic_db_path,
        threshold=0.78,
        embedder=embedder,
    )
    app = create_app(
        settings=settings,
        providers={"ollama": FakeProvider(), "groq": hosted_provider},
        semantic_cache=semantic,
    )

    headers = {"Authorization": "Bearer test-secret-key"}
    with TestClient(app) as client:
        unauth_stats = client.get("/stats")
        assert unauth_stats.status_code == 401

        miss = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "openai/gpt-oss-120b",
                "messages": [{"role": "user", "content": "When will my card arrive?"}],
            },
        )
        exact_hit = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "openai/gpt-oss-120b",
                "messages": [{"role": "user", "content": "  when will MY card arrive? "}],
            },
        )
        sem_hit = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "openai/gpt-oss-120b",
                "messages": [{"role": "user", "content": "How soon does my card get here?"}],
            },
        )
        bypass = client.post(
            "/v1/chat/completions",
            headers={**headers, "X-Cache-Bypass": "true"},
            json={
                "model": "openai/gpt-oss-120b",
                "messages": [{"role": "user", "content": "When will my card arrive?"}],
            },
        )
        stats_resp = client.get("/stats", headers=headers)

    assert len(hosted_provider.calls) == 2

    assert miss.json()["cache_status"] == "miss"
    assert miss.headers["X-Cache-Status"] == "miss"
    assert miss.headers["X-Route"] == "hosted"

    assert exact_hit.json()["cache_status"] == "exact_hit"
    assert exact_hit.json()["route"] == "cache"
    assert exact_hit.json()["cost_usd"] == 0.0
    assert exact_hit.headers["X-Cache-Status"] == "exact_hit"
    assert exact_hit.headers["X-Route"] == "cache"

    assert sem_hit.json()["cache_status"] == "semantic_hit"
    assert sem_hit.json()["route"] == "cache"
    assert sem_hit.json()["cost_usd"] == 0.0
    assert sem_hit.json()["usage"] == {
        "prompt_tokens": 1000,
        "completion_tokens": 500,
        "total_tokens": 1500,
    }
    assert sem_hit.headers["X-Cache-Status"] == "semantic_hit"

    assert bypass.json()["cache_status"] == "bypass"
    assert bypass.headers["X-Cache-Status"] == "bypass"

    unit_cost = (1000 * 0.15 + 500 * 0.60) / 1_000_000.0
    assert stats_resp.status_code == 200
    stats = stats_resp.json()
    assert stats["total_requests"] == 4
    assert stats["exact_hits"] == 1
    assert stats["semantic_hits"] == 1
    assert stats["misses"] == 1
    assert stats["hit_rate"] == pytest.approx(0.5)
    assert stats["total_cost_usd"] == pytest.approx(unit_cost * 2)
    assert stats["cost_avoided_usd"] == pytest.approx(unit_cost * 2)
    assert stats["by_route"]["cache"]["count"] == 2
    assert stats["by_route"]["hosted"]["count"] == 2
    assert stats["by_routed_to"]["openai/gpt-oss-120b"]["count"] == 4


def test_auto_routing_local_hosted_cache_hit_and_headers(tmp_path: Path) -> None:
    """Verify auto routing to local and hosted, repeated auto cache hit, and stats."""
    settings = _make_settings(tmp_path, cache_enabled=True)
    local_provider = FakeProvider(
        result=ProviderResult("Local FAQ answer", 20, 10, 15.0, "stop")
    )
    hosted_provider = FakeProvider(
        result=ProviderResult("Hosted math answer", 1000, 500, 50.0, "stop")
    )
    semantic = SemanticCache(
        db_path=settings.cache.semantic_db_path,
        threshold=0.90,
        embedder=_AppFakeEmbedder(
            {
                "Where is my card?": [1.0, 0.0],
                "Solve math problem": [0.0, 1.0],
            }
        ),
    )
    app = create_app(
        settings=settings,
        providers={"ollama": local_provider, "groq": hosted_provider},
        semantic_cache=semantic,
        router=FakeRouter(hosted_keyword="math"),
    )

    headers = {"Authorization": "Bearer test-secret-key"}
    with TestClient(app) as client:
        local_resp = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Where is my card?"}],
            },
        )
        hosted_resp = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Solve math problem"}],
            },
        )
        cached_resp = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "  solve MATH problem "}],
            },
        )
        stats_resp = client.get("/stats", headers=headers)

    assert local_provider.calls == ["llama3.2:3b"]
    assert hosted_provider.calls == ["openai/gpt-oss-120b"]

    local_body = local_resp.json()
    assert local_body["model"] == "auto"
    assert local_body["route"] == "local"
    assert local_body["routed_to"] == "llama3.2:3b"
    assert local_body["route_reason"] == "fake_local"
    assert local_body["cost_usd"] == 0.0
    assert local_resp.headers["X-Routed-To"] == "llama3.2:3b"
    assert local_resp.headers["X-Route-Reason"] == "fake_local"

    hosted_body = hosted_resp.json()
    expected_hosted_cost = (1000 * 0.15 + 500 * 0.60) / 1_000_000.0
    assert hosted_body["route"] == "hosted"
    assert hosted_body["routed_to"] == "openai/gpt-oss-120b"
    assert hosted_body["route_reason"] == "fake_hosted"
    assert hosted_body["cost_usd"] == pytest.approx(expected_hosted_cost)
    assert hosted_resp.headers["X-Routed-To"] == "openai/gpt-oss-120b"
    assert hosted_resp.headers["X-Route-Reason"] == "fake_hosted"

    cached_body = cached_resp.json()
    assert cached_body["cache_status"] == "exact_hit"
    assert cached_body["route"] == "cache"
    assert cached_body["routed_to"] == "openai/gpt-oss-120b"
    assert cached_body["route_reason"] == "cache"
    assert cached_body["cost_usd"] == 0.0
    assert cached_resp.headers["X-Cache-Status"] == "exact_hit"
    assert cached_resp.headers["X-Routed-To"] == "openai/gpt-oss-120b"
    assert cached_resp.headers["X-Route-Reason"] == "cache"

    stats = stats_resp.json()
    assert stats["by_route"]["local"]["count"] == 1
    assert stats["by_route"]["hosted"]["count"] == 1
    assert stats["by_route"]["cache"]["count"] == 1
    assert stats["by_routed_to"]["llama3.2:3b"]["count"] == 1
    assert stats["by_routed_to"]["openai/gpt-oss-120b"]["count"] == 2
    assert stats["cost_avoided_usd"] == pytest.approx(expected_hosted_cost)


def test_unknown_and_missing_router_fail_at_startup(tmp_path: Path) -> None:
    """Verify unknown router.active or missing embedding model fails clearly."""
    with pytest.raises(ValueError, match="Unknown router.active"):
        create_app(
            settings=_make_settings(tmp_path, router_active="nonexistent"),
            provider=FakeProvider(),
        )

    with pytest.raises(FileNotFoundError, match="Embedding router model file not found"):
        create_app(
            settings=_make_settings(
                tmp_path,
                router_active="embedding",
                router_model_path=tmp_path / "missing.joblib",
            ),
            provider=FakeProvider(),
        )


def test_store_migrates_legacy_db_without_dropping_data(tmp_path: Path) -> None:
    """Verify init_db adds routed_to and route_reason while keeping existing rows."""
    db_path = tmp_path / "legacy.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE request_logs (
                request_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                api_key_id TEXT NOT NULL,
                model TEXT NOT NULL,
                route TEXT NOT NULL,
                cache_status TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                cost_usd REAL NOT NULL,
                latency_ms REAL NOT NULL,
                status INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO request_logs VALUES (
                'old-1', '2026-01-01T00:00:00Z', 'abc123', 'llama3.2:3b',
                'local', 'miss', 10, 5, 0.0, 12.0, 200
            )
            """
        )
        conn.commit()

    store = RequestStore(db_path)
    store.init_db()
    store.log_request(
        RequestLog(
            request_id="new-2",
            api_key_id="abc123",
            model="auto",
            route="hosted",
            routed_to="openai/gpt-oss-120b",
            route_reason="numbers>=2",
            cache_status="miss",
            prompt_tokens=20,
            completion_tokens=10,
            cost_usd=0.001,
            latency_ms=30.0,
            status=200,
        )
    )

    with sqlite3.connect(db_path) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(request_logs)")}
        rows = conn.execute(
            "SELECT request_id, routed_to, route_reason, attempts, fallback_from "
            "FROM request_logs ORDER BY request_id"
        ).fetchall()

    assert {"routed_to", "route_reason", "attempts", "fallback_from"} <= cols
    assert ("new-2", "openai/gpt-oss-120b", "numbers>=2", 1, None) in rows
    assert ("old-1", "", "", 1, None) in rows


def test_gateway_and_ollama_forward_temperature(tmp_path: Path) -> None:
    """Verify gateway passes temperature to provider and Ollama sends options.temperature."""
    import asyncio
    import json
    import httpx
    from gateway.providers.ollama import OllamaProvider

    provider = FakeProvider()
    app = create_app(settings=_make_settings(tmp_path), provider=provider)
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer test-secret-key"},
            json={
                "model": "llama3.2:3b",
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.9,
            },
        )
    assert resp.status_code == 200
    assert provider.temperatures == [0.9]

    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "ok"},
                "done_reason": "stop",
                "prompt_eval_count": 5,
                "eval_count": 2,
            },
        )

    ollama = OllamaProvider(
        base_url="http://localhost:11434",
        timeout_s=10.0,
        transport=httpx.MockTransport(handler),
    )
    asyncio.run(
        ollama.chat(
            model="llama3.2:3b",
            messages=[{"role": "user", "content": "hi"}],
            temperature=0.8,
            max_tokens=150,
        )
    )
    assert captured["body"]["options"] == {"temperature": 0.8, "num_predict": 150}


def test_fallback_from_hosted_to_local_not_cached_and_stats(tmp_path: Path) -> None:
    """Verify hosted failure falls back to local, sets headers, skips cache, and updates stats."""
    settings = _make_settings(
        tmp_path,
        cache_enabled=True,
        fallbacks={"openai/gpt-oss-120b": "llama3.2:3b"},
        max_attempts=2,
        failure_threshold=2,
    )
    failing_groq = FakeProvider(error=ProviderError("down", status_code=503))
    local_ok = FakeProvider(
        result=ProviderResult("Fallback local reply", 20, 10, 12.0, "stop")
    )
    semantic = SemanticCache(
        db_path=settings.cache.semantic_db_path,
        threshold=0.90,
        embedder=_AppFakeEmbedder({"Solve 2+2": [1.0, 0.0]}),
    )
    app = create_app(
        settings=settings,
        providers={"ollama": local_ok, "groq": failing_groq},
        semantic_cache=semantic,
        sleeper=lambda _d: None,
    )

    headers = {"Authorization": "Bearer test-secret-key"}
    with TestClient(app) as client:
        r1 = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "openai/gpt-oss-120b",
                "messages": [{"role": "user", "content": "Solve 2+2"}],
            },
        )
        r2 = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "openai/gpt-oss-120b",
                "messages": [{"role": "user", "content": "Solve 2+2"}],
            },
        )
        stats_resp = client.get("/stats", headers=headers)

    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["route"] == "fallback"
    assert b1["routed_to"] == "llama3.2:3b"
    assert b1["fallback_from"] == "openai/gpt-oss-120b"
    assert b1["attempts"] == 3
    assert b1["cost_usd"] == 0.0
    assert r1.headers["X-Route"] == "fallback"
    assert r1.headers["X-Routed-To"] == "llama3.2:3b"
    assert r1.headers["X-Fallback-From"] == "openai/gpt-oss-120b"
    assert r1.headers["X-Attempts"] == "3"

    # Fallback answers must not be cached, so r2 hits providers again.
    assert r2.status_code == 200
    assert r2.json()["cache_status"] == "miss"
    assert len(local_ok.calls) == 2

    stats = stats_resp.json()
    groq_stats = stats["by_model"]["openai/gpt-oss-120b"]
    assert groq_stats["breaker_state"] == "open"
    assert groq_stats["retries"] == 2
    assert groq_stats["fallbacks"] == 2


def test_502_and_503_when_no_fallback_configured(tmp_path: Path) -> None:
    """Verify 502 on exhausted retries and 503 when breaker is open without fallback."""
    now = {"t": 10.0}
    settings = _make_settings(
        tmp_path,
        fallbacks={},
        max_attempts=1,
        failure_threshold=1,
    )
    failing_local = FakeProvider(error=ProviderError("down", status_code=503))
    app = create_app(
        settings=settings,
        providers={"ollama": failing_local, "groq": FakeProvider()},
        clock=lambda: now["t"],
        sleeper=lambda _d: None,
    )

    headers = {"Authorization": "Bearer test-secret-key"}
    with TestClient(app) as client:
        r_502 = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "llama3.2:3b",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        r_503 = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "llama3.2:3b",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        stats_resp = client.get("/stats", headers=headers)

    assert r_502.status_code == 502
    assert r_503.status_code == 503
    assert len(failing_local.calls) == 1
    model_stats = stats_resp.json()["by_model"]["llama3.2:3b"]
    assert model_stats["breaker_state"] == "open"
    assert model_stats["fail_fast_rejections"] == 1


def test_fallback_on_rate_limit_flag_true_and_false(tmp_path: Path) -> None:
    """Verify fallback_on_rate_limit switches between local fallback and HTTP 429."""
    for allow_fallback in (True, False):
        sub_dir = tmp_path / f"fb_{allow_fallback}"
        settings = _make_settings(
            sub_dir,
            fallbacks={"openai/gpt-oss-120b": "llama3.2:3b"},
            max_attempts=2,
            failure_threshold=5,
            fallback_on_rate_limit=allow_fallback,
        )
        limited_groq = FakeProvider(
            error=RateLimitError("rate limited", retry_after_s=60.0)
        )
        local_ok = FakeProvider(
            result=ProviderResult("local fallback", 10, 5, 10.0, "stop")
        )
        app = create_app(
            settings=settings,
            providers={"ollama": local_ok, "groq": limited_groq},
            sleeper=lambda _d: None,
        )

        with TestClient(app) as client:
            resp = client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer test-secret-key"},
                json={
                    "model": "openai/gpt-oss-120b",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )

        if allow_fallback:
            assert resp.status_code == 200
            assert resp.json()["route"] == "fallback"
            assert resp.json()["routed_to"] == "llama3.2:3b"
            assert resp.json()["fallback_from"] == "openai/gpt-oss-120b"
        else:
            assert resp.status_code == 429
            assert resp.headers["Retry-After"] == "60"


def test_create_app_injects_clock_sleeper_and_rng(tmp_path: Path) -> None:
    """Verify create_app wires injected clock, sleeper, and rng into reliability."""
    from dataclasses import replace

    now = {"t": 0.0}
    sleeps: list[float] = []
    base = _make_settings(
        tmp_path,
        fallbacks={},
        max_attempts=3,
        failure_threshold=2,
    )
    settings = replace(
        base,
        reliability=replace(
            base.reliability,
            retry=replace(base.reliability.retry, jitter=True),
        ),
    )

    def _advance(sec: float) -> None:
        sleeps.append(sec)
        now["t"] += sec

    class _FlakyOnce:
        def __init__(self) -> None:
            self.calls = 0

        async def chat(self, model, messages, temperature=None, max_tokens=None):
            self.calls += 1
            if self.calls == 1:
                raise ProviderError("transient", status_code=503)
            return ProviderResult("ok", 10, 5, 5.0, "stop")

    app = create_app(
        settings=settings,
        providers={"ollama": _FlakyOnce(), "groq": FakeProvider()},
        clock=lambda: now["t"],
        sleeper=_advance,
        rng=lambda: 0.5,
    )
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer test-secret-key"},
            json={
                "model": "llama3.2:3b",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )

    assert resp.status_code == 200
    assert resp.json()["attempts"] == 2
    assert sleeps == [0.05]
    assert now["t"] == pytest.approx(0.05)
