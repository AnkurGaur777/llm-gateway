import json
import logging
import sys
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Callable

from fastapi import Depends, FastAPI, Request, Response
from fastapi.responses import JSONResponse

from .auth import make_auth_dependency
from .cache.base import Cache, CacheHit
from .cache.exact import ExactCache
from .cache.semantic import SemanticCache
from .config import Settings, load_settings
from .limits import DailyUsageTracker, RateLimiter
from .pricing import ModelPrice, compute_cost, load_pricing
from .providers.base import Provider, ProviderResult, RateLimitError
from .providers.groq import GroqProvider
from .providers.ollama import OllamaProvider
from .reliability import (
    CircuitBreaker,
    ProviderUnavailableError,
    ResilientProvider,
    RetryPolicy,
)
from .router import (
    AlwaysHostedRouter,
    AlwaysLocalRouter,
    EmbeddingRouter,
    Router,
    RuleRouter,
)
from .schemas import ChatChoice, ChatMessage, ChatRequest, ChatResponse, UsageInfo
from .store import RequestLog, RequestStore


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra = getattr(record, "fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        return json.dumps(payload, default=str)


def _configure_logger() -> logging.Logger:
    logger = logging.getLogger("gateway")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(_JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def _build_default_providers(cfg: Settings) -> dict[str, Provider]:
    reasoning_by_model = {
        name: spec.reasoning_effort
        for name, spec in cfg.models.items()
        if spec.reasoning_effort
    }
    return {
        "ollama": OllamaProvider(
            base_url=cfg.ollama_base_url,
            timeout_s=cfg.request_timeout_s,
        ),
        "groq": GroqProvider(
            api_key=cfg.groq_api_key,
            base_url=cfg.groq_base_url,
            timeout_s=cfg.groq_timeout_s,
            reasoning_effort_by_model=reasoning_by_model,
        ),
    }


def _wrap_providers(
    raw_providers: dict[str, Provider],
    cfg: Settings,
    clock: Callable[[], float] | None = None,
    sleeper: Callable[[float], Any] | None = None,
    rng: Callable[[], float] | None = None,
) -> dict[str, ResilientProvider]:
    retry_cfg = cfg.reliability.retry
    breaker_cfg = cfg.reliability.breaker

    def _make_retry() -> RetryPolicy:
        kwargs: dict[str, Any] = {
            "max_attempts": retry_cfg.max_attempts,
            "base_delay_s": retry_cfg.base_delay_s,
            "max_delay_s": retry_cfg.max_delay_s,
            "jitter": retry_cfg.jitter,
            "max_retry_after_s": retry_cfg.max_retry_after_s,
        }
        if sleeper is not None:
            kwargs["sleeper"] = sleeper
        if rng is not None:
            kwargs["rng"] = rng
        return RetryPolicy(**kwargs)

    def _make_breaker() -> CircuitBreaker:
        kwargs: dict[str, Any] = {
            "failure_threshold": breaker_cfg.failure_threshold,
            "window_s": breaker_cfg.window_s,
            "cooldown_s": breaker_cfg.cooldown_s,
            "half_open_max_calls": breaker_cfg.half_open_max_calls,
        }
        if clock is not None:
            kwargs["clock"] = clock
        return CircuitBreaker(**kwargs)

    wrapped: dict[str, ResilientProvider] = {}
    for name, prov in raw_providers.items():
        if isinstance(prov, ResilientProvider):
            wrapped[name] = prov
        else:
            wrapped[name] = ResilientProvider(
                provider=prov,
                retry_policy=_make_retry(),
                breaker_factory=_make_breaker,
            )
    return wrapped


def _build_router(cfg: Settings, router: Router | None) -> Router:
    if router is not None:
        return router

    active = cfg.router.active
    if active == "always_local":
        return AlwaysLocalRouter()
    if active == "always_hosted":
        return AlwaysHostedRouter()
    if active == "rule":
        return RuleRouter(
            min_numbers=cfg.router.min_numbers,
            keywords=cfg.router.keywords,
            max_prompt_chars=cfg.router.max_prompt_chars,
        )
    if active == "embedding":
        if not cfg.router.model_path.exists():
            raise FileNotFoundError(
                f"Embedding router model file not found: {cfg.router.model_path}"
            )
        return EmbeddingRouter.load(cfg.router.model_path)
    raise ValueError(
        f"Unknown router.active value '{active}'. "
        "Allowed: always_local, always_hosted, rule, embedding"
    )


def _build_caches(
    cfg: Settings,
    exact_cache: Cache | None,
    semantic_cache: Cache | None,
) -> tuple[Cache | None, Cache | None]:
    if not cfg.cache.enabled:
        return None, None
    resolved_exact = exact_cache
    if resolved_exact is None and cfg.cache.exact_enabled:
        resolved_exact = ExactCache(
            db_path=cfg.cache.exact_db_path,
            ttl_s=cfg.cache.ttl_s,
            max_entries=cfg.cache.max_entries,
        )
    resolved_semantic = semantic_cache
    if resolved_semantic is None and cfg.cache.semantic_enabled:
        resolved_semantic = SemanticCache(
            db_path=cfg.cache.semantic_db_path,
            embedding_model=cfg.cache.embedding_model,
            threshold=cfg.cache.semantic_threshold,
            ttl_s=cfg.cache.ttl_s,
            max_entries=cfg.cache.max_entries,
        )
    return resolved_exact, resolved_semantic


def _failure_headers(
    request_id: str,
    route: str,
    routed_to: str,
    route_reason: str,
    cache_status: str,
    attempts: int,
    fallback_from: str | None = None,
    retry_after_s: float | None = None,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, str]:
    headers = {
        "X-Cost-USD": "0.000000",
        "X-Route": route,
        "X-Routed-To": routed_to,
        "X-Route-Reason": route_reason,
        "X-Cache-Status": cache_status,
        "X-Attempts": str(attempts),
        "X-Request-ID": request_id,
    }
    if fallback_from is not None:
        headers["X-Fallback-From"] = fallback_from
    if retry_after_s is not None:
        retry_val = int(retry_after_s) if retry_after_s.is_integer() else retry_after_s
        headers["Retry-After"] = str(retry_val)
    if extra_headers:
        headers.update(extra_headers)
    return headers


def _compute_stats(
    rows: list[tuple[str, str, str, str, int, int, float, str | None]],
    pricing: dict[str, ModelPrice],
    cfg: Settings,
    resilient_providers: dict[str, ResilientProvider],
    key_aggregates: dict[str, dict[str, float | int]],
    usage_tracker: DailyUsageTracker,
) -> dict[str, Any]:
    total_requests = len(rows)
    exact_hits = sum(1 for row in rows if row[3] == "exact_hit")
    semantic_hits = sum(1 for row in rows if row[3] == "semantic_hit")
    misses = sum(1 for row in rows if row[3] == "miss")
    hit_rate = (
        round((exact_hits + semantic_hits) / total_requests, 6)
        if total_requests
        else 0.0
    )
    total_cost = round(sum(float(row[6]) for row in rows), 6)
    cost_avoided = round(
        sum(
            compute_cost(pricing, row[2] or row[0], int(row[4]), int(row[5]))
            for row in rows
            if row[3] in ("exact_hit", "semantic_hit")
        ),
        6,
    )

    by_route: dict[str, dict[str, float | int]] = {}
    for route_name in ("local", "hosted", "cache", "fallback", "budget_downgrade"):
        subset = [row for row in rows if row[1] == route_name]
        count = len(subset)
        avg_cost = round(sum(float(r[6]) for r in subset) / count, 6) if count else 0.0
        by_route[route_name] = {"count": count, "avg_cost_usd": avg_cost}

    routed_groups: dict[str, list[float]] = {}
    for row in rows:
        target_model = row[2] or row[0]
        routed_groups.setdefault(target_model, []).append(float(row[6]))
    by_routed_to = {
        target_model: {
            "count": len(costs),
            "avg_cost_usd": round(sum(costs) / len(costs), 6),
        }
        for target_model, costs in sorted(routed_groups.items())
    }

    by_model: dict[str, dict[str, Any]] = {}
    for model_name, spec in sorted(cfg.models.items()):
        if model_name == "auto" or spec.provider == "auto":
            continue
        prov = resilient_providers.get(spec.provider)
        if prov is None:
            continue
        breaker = prov.get_breaker(model_name)
        fallbacks = sum(1 for row in rows if row[7] == model_name)
        by_model[model_name] = {
            "breaker_state": breaker.state,
            "retries": int(prov.retries_by_model.get(model_name, 0)),
            "fallbacks": fallbacks,
            "fail_fast_rejections": int(breaker.fail_fast_rejections),
        }

    by_key = {
        key_id: {
            "requests": int(vals["completed_requests"]) + int(vals["rejected"]),
            "cost_usd": round(float(vals["cost_usd"]), 6),
            "cache_hits": int(vals["cache_hits"]),
            "downgrades": int(vals["downgrades"]),
            "rejected": int(vals["rejected"]),
            "spent_today_usd": round(usage_tracker.get(key_id).spent_usd, 6),
            "daily_budget_usd": round(cfg.keys.for_key(key_id).daily_budget_usd, 6),
        }
        for key_id, vals in sorted(key_aggregates.items())
    }

    return {
        "total_requests": total_requests,
        "exact_hits": exact_hits,
        "semantic_hits": semantic_hits,
        "misses": misses,
        "hit_rate": hit_rate,
        "total_cost_usd": total_cost,
        "cost_avoided_usd": cost_avoided,
        "by_route": by_route,
        "by_routed_to": by_routed_to,
        "by_model": by_model,
        "by_key": by_key,
    }


def _last_user_prompt(body: ChatRequest) -> str:
    for msg in reversed(body.messages):
        if msg.role.strip().lower() == "user":
            return msg.content
    return body.messages[-1].content


def _response_from_completion(
    request_id: str,
    model: str,
    text: str,
    finish_reason: str,
    prompt_tokens: int,
    completion_tokens: int,
    cost_usd: float,
    route: str,
    routed_to: str,
    route_reason: str,
    cache_status: str,
    response: Response,
    fallback_from: str | None = None,
    attempts: int = 1,
) -> ChatResponse:
    response.headers["X-Cost-USD"] = f"{cost_usd:.6f}"
    response.headers["X-Route"] = route
    response.headers["X-Routed-To"] = routed_to
    response.headers["X-Route-Reason"] = route_reason
    response.headers["X-Cache-Status"] = cache_status
    response.headers["X-Attempts"] = str(attempts)
    response.headers["X-Request-ID"] = request_id
    if fallback_from is not None:
        response.headers["X-Fallback-From"] = fallback_from

    return ChatResponse(
        id=f"chatcmpl-{request_id}",
        model=model,
        choices=[
            ChatChoice(
                index=0,
                message=ChatMessage(role="assistant", content=text),
                finish_reason=finish_reason,
            )
        ],
        usage=UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
        cost_usd=cost_usd,
        route=route,
        routed_to=routed_to,
        route_reason=route_reason,
        fallback_from=fallback_from,
        attempts=attempts,
        cache_status=cache_status,
        request_id=request_id,
    )


def _failure_response(
    exc: ProviderUnavailableError,
    request_id: str,
    requested_model: str,
    api_key_id: str,
    route: str,
    routed_to: str,
    route_reason: str,
    cache_status: str,
    attempts: int,
    elapsed_ms: float,
    fallback_from: str | None,
    store: RequestStore,
    logger: logging.Logger,
    usage_tracker: DailyUsageTracker,
    is_downgrade: bool = False,
    extra_headers: dict[str, str] | None = None,
) -> JSONResponse:
    if exc.circuit_open:
        status_code = 503
        detail = f"Service unavailable (circuit breaker open): {exc}"
        retry_after_s = None
    elif isinstance(exc.cause, RateLimitError):
        status_code = 429
        detail = str(exc.cause)
        retry_after_s = exc.cause.retry_after_s
    else:
        status_code = 502
        detail = f"Upstream provider error: {exc}"
        retry_after_s = None

    store.log_request(
        RequestLog(
            request_id=request_id,
            api_key_id=api_key_id,
            model=requested_model,
            route=route,
            routed_to=routed_to,
            route_reason=route_reason,
            attempts=attempts,
            fallback_from=fallback_from,
            cache_status=cache_status,
            prompt_tokens=0,
            completion_tokens=0,
            cost_usd=0.0,
            latency_ms=elapsed_ms,
            status=status_code,
            timestamp=usage_tracker.now_iso(),
        )
    )
    usage_tracker.record_completion(
        api_key_id, cost_usd=0.0, is_cache_hit=False, is_downgrade=is_downgrade
    )
    logger.error(
        "provider_failure",
        extra={
            "fields": {
                "request_id": request_id,
                "api_key_id": api_key_id,
                "model": requested_model,
                "route": route,
                "routed_to": routed_to,
                "fallback_from": fallback_from,
                "attempts": attempts,
                "status": status_code,
                "error": detail,
            }
        },
    )
    return JSONResponse(
        status_code=status_code,
        content={"detail": detail},
        headers=_failure_headers(
            request_id=request_id,
            route=route,
            routed_to=routed_to,
            route_reason=route_reason,
            cache_status=cache_status,
            attempts=attempts,
            fallback_from=fallback_from,
            retry_after_s=retry_after_s,
            extra_headers=extra_headers,
        ),
    )


def create_app(
    settings: Settings | None = None,
    providers: dict[str, Provider] | None = None,
    provider: Provider | None = None,
    exact_cache: Cache | None = None,
    semantic_cache: Cache | None = None,
    router: Router | None = None,
    clock: Callable[[], float] | None = None,
    sleeper: Callable[[float], Any] | None = None,
    rng: Callable[[], float] | None = None,
) -> FastAPI:
    """Create and configure the FastAPI gateway application."""
    cfg = settings or load_settings()
    pricing = load_pricing(cfg.pricing_path)
    store = RequestStore(cfg.db_path)

    if providers is not None:
        raw_providers = providers
    elif provider is not None:
        raw_providers = {"ollama": provider, "groq": provider}
    else:
        raw_providers = _build_default_providers(cfg)

    resilient_providers = _wrap_providers(
        raw_providers, cfg, clock=clock, sleeper=sleeper, rng=rng
    )
    active_router = _build_router(cfg, router)
    active_exact, active_semantic = _build_caches(cfg, exact_cache, semantic_cache)
    logger = _configure_logger()
    require_api_key = make_auth_dependency(cfg.api_keys)
    rate_limiter = RateLimiter(clock=clock)
    usage_tracker = DailyUsageTracker(store, clock=clock)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        store.init_db()
        usage_tracker.refresh()
        yield

    application = FastAPI(title="llm-gateway", lifespan=lifespan)

    @application.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request.state.request_id = request_id
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "http_request",
            extra={
                "fields": {
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "latency_ms": elapsed_ms,
                }
            },
        )
        return response

    @application.get("/health")
    async def health() -> dict[str, str]:
        """Return service health status."""
        return {"status": "ok"}

    @application.get("/stats")
    async def stats(
        _api_key_id: str = Depends(require_api_key),
    ) -> dict[str, Any]:
        """Return aggregate cache, cost, route, key, and model reliability statistics."""
        return _compute_stats(
            store.fetch_stats(),
            pricing,
            cfg,
            resilient_providers,
            store.fetch_key_aggregates(),
            usage_tracker,
        )

    @application.get("/v1/usage")
    async def usage(
        api_key_id: str = Depends(require_api_key),
    ) -> dict[str, Any]:
        """Return rate-limit and UTC-day spend/count metrics for the calling key."""
        key_cfg = cfg.keys.for_key(api_key_id)
        day_stats = usage_tracker.get(api_key_id)
        tokens_remaining = rate_limiter.remaining(api_key_id, key_cfg.rpm)
        resets_at, _ = usage_tracker.resets_at_and_wait()
        spent_today = round(day_stats.spent_usd, 6)
        budget = round(key_cfg.daily_budget_usd, 6)
        return {
            "api_key_id": api_key_id,
            "rpm_limit": key_cfg.rpm,
            "tokens_remaining": tokens_remaining,
            "spent_today_usd": spent_today,
            "daily_budget_usd": budget,
            "remaining_usd": round(max(0.0, budget - spent_today), 6),
            "requests_today": day_stats.completed_requests + day_stats.rejected,
            "cache_hits_today": day_stats.cache_hits,
            "downgrades_today": day_stats.downgrades,
            "rejected_today": day_stats.rejected,
            "resets_at": resets_at,
        }

    @application.post("/v1/chat/completions", response_model=ChatResponse)
    async def chat_completions(
        body: ChatRequest,
        request: Request,
        response: Response,
        api_key_id: str = Depends(require_api_key),
    ) -> ChatResponse | JSONResponse:
        """Route chat requests through rate limits, caches, budgets, and providers."""
        request_id: str = request.state.request_id
        requested_model = body.model or cfg.default_local_model
        if requested_model != "auto" and requested_model not in cfg.models:
            allowed_set = sorted({*cfg.models.keys(), "auto"})
            allowed = ", ".join(allowed_set)
            return JSONResponse(
                status_code=400,
                content={
                    "detail": f"Unknown model '{requested_model}'. Allowed models: {allowed}"
                },
                headers={"X-Request-ID": request_id},
            )

        key_cfg = cfg.keys.for_key(api_key_id)
        allowed, rl_remaining, rl_retry_after = rate_limiter.consume(
            api_key_id, key_cfg.rpm
        )
        rl_headers = {
            "X-RateLimit-Limit": str(key_cfg.rpm),
            "X-RateLimit-Remaining": str(rl_remaining),
        }
        if not allowed:
            store.log_rejection(
                api_key_id=api_key_id,
                reason="rate_limit_exceeded",
                timestamp=usage_tracker.now_iso(),
            )
            usage_tracker.record_rejection(api_key_id)
            logger.warning(
                "rate_limit_exceeded",
                extra={
                    "fields": {
                        "request_id": request_id,
                        "api_key_id": api_key_id,
                        "model": requested_model,
                        "rpm_limit": key_cfg.rpm,
                        "retry_after_s": rl_retry_after,
                        "rate_limited": True,
                        "budget_exceeded": False,
                        "budget_downgrade": False,
                    }
                },
            )
            return JSONResponse(
                status_code=429,
                content={
                    "error": {
                        "type": "rate_limit_exceeded",
                        "message": f"Rate limit exceeded. Retry after {rl_retry_after} seconds.",
                    }
                },
                headers={
                    "Retry-After": str(rl_retry_after),
                    "X-Request-ID": request_id,
                    **rl_headers,
                },
            )

        bypass = (
            request.headers.get("X-Cache-Bypass", "").strip().lower()
            in {"true", "1", "yes"}
        )
        cache_req = body.model_copy(update={"model": requested_model})

        start = time.perf_counter()
        hit: CacheHit | None = None
        if cfg.cache.enabled and not bypass:
            if cfg.cache.exact_enabled and active_exact is not None:
                hit = active_exact.lookup(cache_req)
            if (
                hit is None
                and cfg.cache.semantic_enabled
                and active_semantic is not None
            ):
                hit = active_semantic.lookup(cache_req)

        if hit is not None:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            cache_status = "exact_hit" if hit.hit_type == "exact" else "semantic_hit"
            route = "cache"
            routed_to = hit.routed_to or requested_model
            route_reason = "cache"
            store.log_request(
                RequestLog(
                    request_id=request_id,
                    api_key_id=api_key_id,
                    model=requested_model,
                    route=route,
                    routed_to=routed_to,
                    route_reason=route_reason,
                    attempts=1,
                    fallback_from=None,
                    cache_status=cache_status,
                    prompt_tokens=hit.prompt_tokens,
                    completion_tokens=hit.completion_tokens,
                    cost_usd=0.0,
                    latency_ms=elapsed_ms,
                    status=200,
                    timestamp=usage_tracker.now_iso(),
                )
            )
            usage_tracker.record_completion(
                api_key_id, cost_usd=0.0, is_cache_hit=True, is_downgrade=False
            )
            for hdr, val in rl_headers.items():
                response.headers[hdr] = val
            return _response_from_completion(
                request_id=request_id,
                model=requested_model,
                text=hit.text,
                finish_reason=hit.finish_reason,
                prompt_tokens=hit.prompt_tokens,
                completion_tokens=hit.completion_tokens,
                cost_usd=0.0,
                route=route,
                routed_to=routed_to,
                route_reason=route_reason,
                cache_status=cache_status,
                response=response,
                fallback_from=None,
                attempts=1,
            )

        if requested_model == "auto":
            decision, route_reason = active_router.route(_last_user_prompt(body))
            routed_to = (
                cfg.router.hosted_model
                if decision == "hosted"
                else cfg.router.local_model
            )
            model_spec = cfg.models.get(routed_to)
            if model_spec is None:
                return JSONResponse(
                    status_code=502,
                    content={"detail": f"Routed model '{routed_to}' is not configured"},
                    headers={"X-Request-ID": request_id, **rl_headers},
                )
        else:
            routed_to = requested_model
            route_reason = "explicit"
            model_spec = cfg.models[requested_model]

        route = model_spec.route
        budget_downgrade = False
        model_price = pricing.get(routed_to)
        incurs_cost = (model_spec.route == "hosted") or (
            model_price is not None
            and (
                model_price.input_per_1m > 0.0
                or model_price.output_per_1m > 0.0
            )
        )
        if incurs_cost:
            spent_today = usage_tracker.get(api_key_id).spent_usd
            if spent_today >= key_cfg.daily_budget_usd:
                if key_cfg.on_budget_exceeded == "reject":
                    _, wait_s = usage_tracker.resets_at_and_wait()
                    store.log_rejection(
                        api_key_id=api_key_id,
                        reason="budget_exceeded",
                        timestamp=usage_tracker.now_iso(),
                    )
                    usage_tracker.record_rejection(api_key_id)
                    spent_rounded = round(spent_today, 6)
                    budget_rounded = round(key_cfg.daily_budget_usd, 6)
                    logger.warning(
                        "budget_exceeded",
                        extra={
                            "fields": {
                                "request_id": request_id,
                                "api_key_id": api_key_id,
                                "model": requested_model,
                                "spent_usd": spent_rounded,
                                "budget_usd": budget_rounded,
                                "retry_after_s": wait_s,
                                "rate_limited": False,
                                "budget_exceeded": True,
                                "budget_downgrade": False,
                            }
                        },
                    )
                    return JSONResponse(
                        status_code=429,
                        content={
                            "error": {
                                "type": "budget_exceeded",
                                "message": (
                                    f"Daily budget exceeded ({spent_rounded:.6f} "
                                    f">= {budget_rounded:.6f} USD)."
                                ),
                                "spent_usd": spent_rounded,
                                "budget_usd": budget_rounded,
                            },
                            "spent_usd": spent_rounded,
                            "budget_usd": budget_rounded,
                        },
                        headers={
                            "Retry-After": str(wait_s),
                            "X-Request-ID": request_id,
                            **rl_headers,
                        },
                    )

                downgrade_model = (
                    cfg.router.local_model
                    if cfg.router.local_model in cfg.models
                    else cfg.default_local_model
                )
                downgrade_spec = cfg.models.get(downgrade_model)
                if downgrade_spec is None:
                    return JSONResponse(
                        status_code=502,
                        content={
                            "detail": f"Downgrade model '{downgrade_model}' is not configured"
                        },
                        headers={"X-Request-ID": request_id, **rl_headers},
                    )
                routed_to = downgrade_model
                model_spec = downgrade_spec
                route = "budget_downgrade"
                budget_downgrade = True

        selected_provider = resilient_providers.get(model_spec.provider)
        if selected_provider is None:
            return JSONResponse(
                status_code=502,
                content={"detail": f"Provider '{model_spec.provider}' is not configured"},
                headers={"X-Request-ID": request_id, **rl_headers},
            )

        extra_headers = dict(rl_headers)
        if budget_downgrade:
            extra_headers["X-Budget-Downgrade"] = "true"

        cache_status = "bypass" if bypass else "miss"
        messages = [msg.model_dump() for msg in body.messages]
        fallback_from: str | None = None

        try:
            res = await selected_provider.chat_resilient(
                model=routed_to,
                messages=messages,
                temperature=body.temperature,
                max_tokens=body.max_tokens,
            )
            result: ProviderResult = res.result
            attempts = res.attempts
        except ProviderUnavailableError as exc:
            if (
                isinstance(exc.cause, RateLimitError)
                and not cfg.reliability.fallback_on_rate_limit
            ):
                fallback_model = None
            else:
                fallback_model = cfg.reliability.fallbacks.get(routed_to)
            if fallback_model is None or fallback_model not in cfg.models:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                return _failure_response(
                    exc=exc,
                    request_id=request_id,
                    requested_model=requested_model,
                    api_key_id=api_key_id,
                    route=route,
                    routed_to=routed_to,
                    route_reason=route_reason,
                    cache_status=cache_status,
                    attempts=exc.attempts,
                    elapsed_ms=elapsed_ms,
                    fallback_from=None,
                    store=store,
                    logger=logger,
                    usage_tracker=usage_tracker,
                    is_downgrade=budget_downgrade,
                    extra_headers=extra_headers,
                )

            fb_spec = cfg.models[fallback_model]
            fb_provider = resilient_providers.get(fb_spec.provider)
            if fb_provider is None:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                return _failure_response(
                    exc=exc,
                    request_id=request_id,
                    requested_model=requested_model,
                    api_key_id=api_key_id,
                    route=route,
                    routed_to=routed_to,
                    route_reason=route_reason,
                    cache_status=cache_status,
                    attempts=exc.attempts,
                    elapsed_ms=elapsed_ms,
                    fallback_from=None,
                    store=store,
                    logger=logger,
                    usage_tracker=usage_tracker,
                    is_downgrade=budget_downgrade,
                    extra_headers=extra_headers,
                )

            fallback_from = routed_to
            try:
                fb_res = await fb_provider.chat_resilient(
                    model=fallback_model,
                    messages=messages,
                    temperature=body.temperature,
                    max_tokens=body.max_tokens,
                )
                result = fb_res.result
                attempts = exc.attempts + fb_res.attempts
                routed_to = fallback_model
                route = "fallback"
            except ProviderUnavailableError as fb_exc:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                return _failure_response(
                    exc=fb_exc,
                    request_id=request_id,
                    requested_model=requested_model,
                    api_key_id=api_key_id,
                    route="fallback",
                    routed_to=fallback_model,
                    route_reason=route_reason,
                    cache_status=cache_status,
                    attempts=exc.attempts + fb_exc.attempts,
                    elapsed_ms=elapsed_ms,
                    fallback_from=fallback_from,
                    store=store,
                    logger=logger,
                    usage_tracker=usage_tracker,
                    is_downgrade=budget_downgrade,
                    extra_headers=extra_headers,
                )

        # Never cache fallback or budget-downgrade answers under the original model key.
        if (
            fallback_from is None
            and not budget_downgrade
            and cfg.cache.enabled
            and not bypass
        ):
            if cfg.cache.exact_enabled and active_exact is not None:
                active_exact.store(cache_req, result, routed_to=routed_to)
            if cfg.cache.semantic_enabled and active_semantic is not None:
                active_semantic.store(cache_req, result, routed_to=routed_to)

        cost_usd = (
            0.0
            if budget_downgrade
            else compute_cost(
                pricing, routed_to, result.prompt_tokens, result.completion_tokens
            )
        )
        store.log_request(
            RequestLog(
                request_id=request_id,
                api_key_id=api_key_id,
                model=requested_model,
                route=route,
                routed_to=routed_to,
                route_reason=route_reason,
                attempts=attempts,
                fallback_from=fallback_from,
                cache_status=cache_status,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                cost_usd=cost_usd,
                latency_ms=result.latency_ms,
                status=200,
                timestamp=usage_tracker.now_iso(),
            )
        )
        usage_tracker.record_completion(
            api_key_id, cost_usd=cost_usd, is_cache_hit=False, is_downgrade=budget_downgrade
        )
        logger.info(
            "chat_completion",
            extra={
                "fields": {
                    "request_id": request_id,
                    "api_key_id": api_key_id,
                    "model": requested_model,
                    "route": route,
                    "routed_to": routed_to,
                    "route_reason": route_reason,
                    "fallback_from": fallback_from,
                    "attempts": attempts,
                    "cache_status": cache_status,
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "cost_usd": cost_usd,
                    "latency_ms": round(result.latency_ms, 2),
                    "rate_limited": False,
                    "budget_exceeded": False,
                    "budget_downgrade": budget_downgrade,
                }
            },
        )

        for hdr, val in extra_headers.items():
            response.headers[hdr] = val

        return _response_from_completion(
            request_id=request_id,
            model=requested_model,
            text=result.text,
            finish_reason=result.finish_reason,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            cost_usd=cost_usd,
            route=route,
            routed_to=routed_to,
            route_reason=route_reason,
            cache_status=cache_status,
            response=response,
            fallback_from=fallback_from,
            attempts=attempts,
        )

    return application


app = create_app()
