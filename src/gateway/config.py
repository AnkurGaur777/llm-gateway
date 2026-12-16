import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from .auth import hash_api_key


@dataclass(frozen=True)
class ModelConfig:
    """Routing and provider options for a configured model."""

    provider: str
    route: str
    reasoning_effort: str | None = None


@dataclass(frozen=True)
class CacheConfig:
    """Configuration for exact and semantic gateway caches."""

    enabled: bool = False
    exact_enabled: bool = True
    semantic_enabled: bool = True
    exact_db_path: Path = Path("data/cache_exact.db")
    semantic_db_path: Path = Path("data/cache_semantic.db")
    ttl_s: float = 86400.0
    max_entries: int = 10000
    semantic_threshold: float = 0.78
    embedding_model: str = "all-MiniLM-L6-v2"


@dataclass(frozen=True)
class RouterConfig:
    """Configuration for live prompt routing."""

    active: str = "rule"
    local_model: str = "llama3.2:3b"
    hosted_model: str = "openai/gpt-oss-120b"
    min_numbers: int = 2
    max_prompt_chars: int = 400
    keywords: tuple[str, ...] = ()
    model_path: Path = Path("data/router_model.joblib")
    embedding_model: str = "all-MiniLM-L6-v2"


@dataclass(frozen=True)
class JudgeConfig:
    """Configuration for offline Gemini LLM-as-judge evaluation."""

    model: str = "gemini-3.5-flash-lite"
    temperature: float = 0.0
    rpm: int = 12
    daily_call_budget: int = 450
    sample_size: int = 150
    human_sample_size: int = 30
    max_output_tokens: int = 400
    results_dir: Path = Path("results/judge")
    runs_dir: Path = Path("results/runs")
    bootstrap_resamples: int = 1000


@dataclass(frozen=True)
class RetryConfig:
    """Configuration for exponential backoff retries."""

    max_attempts: int = 3
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0
    jitter: bool = True
    max_retry_after_s: float = 20.0


@dataclass(frozen=True)
class BreakerConfig:
    """Configuration for per-model circuit breakers."""

    failure_threshold: int = 5
    window_s: float = 30.0
    cooldown_s: float = 20.0
    half_open_max_calls: int = 1


@dataclass(frozen=True)
class ReliabilityConfig:
    """Combined retry, circuit breaker, and fallback configuration."""

    fallback_on_rate_limit: bool = True
    retry: RetryConfig = field(default_factory=RetryConfig)
    breaker: BreakerConfig = field(default_factory=BreakerConfig)
    fallbacks: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class KeyLimitConfig:
    """Rate limit and daily budget policy for an API key."""

    rpm: int = 60
    daily_budget_usd: float = 0.50
    on_budget_exceeded: str = "reject"


@dataclass(frozen=True)
class KeysConfig:
    """Default and per-key-hash overrides for rate limits and budgets."""

    default: KeyLimitConfig = field(default_factory=KeyLimitConfig)
    overrides: dict[str, KeyLimitConfig] = field(default_factory=dict)

    def for_key(self, api_key_id: str) -> KeyLimitConfig:
        """Return the effective limit policy for a hashed api_key_id."""
        return self.overrides.get(api_key_id, self.default)


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the LLM gateway."""

    root_dir: Path
    ollama_base_url: str
    groq_base_url: str
    groq_timeout_s: float
    default_local_model: str
    request_timeout_s: float
    db_path: Path
    pricing_path: Path
    api_keys: frozenset[str]
    groq_api_key: str = ""
    gemini_api_key: str = ""
    models: dict[str, ModelConfig] = field(default_factory=dict)
    cache: CacheConfig = field(default_factory=CacheConfig)
    router: RouterConfig = field(default_factory=RouterConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    reliability: ReliabilityConfig = field(default_factory=ReliabilityConfig)
    keys: KeysConfig = field(default_factory=KeysConfig)


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _resolve_path(root: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else root / path


def parse_api_keys(raw: str) -> frozenset[str]:
    """Parse comma-separated API keys into a trimmed set."""
    return frozenset(item.strip() for item in raw.split(",") if item.strip())


def _parse_models(raw_models: dict[str, Any]) -> dict[str, ModelConfig]:
    return {
        str(name): ModelConfig(
            provider=str(spec["provider"]),
            route=str(spec["route"]),
            reasoning_effort=(
                str(spec["reasoning_effort"])
                if spec.get("reasoning_effort") is not None
                else None
            ),
        )
        for name, spec in raw_models.items()
    }


def _parse_cache(root: Path, cfg: dict[str, Any]) -> CacheConfig:
    raw = cfg.get("cache") or {}
    sweep = cfg.get("sweep") or {}
    if not raw:
        return CacheConfig()
    return CacheConfig(
        enabled=bool(raw.get("enabled", False)),
        exact_enabled=bool(raw.get("exact_enabled", True)),
        semantic_enabled=bool(raw.get("semantic_enabled", True)),
        exact_db_path=_resolve_path(
            root, str(raw.get("exact_db_path", "data/cache_exact.db"))
        ),
        semantic_db_path=_resolve_path(
            root, str(raw.get("semantic_db_path", "data/cache_semantic.db"))
        ),
        ttl_s=float(raw.get("ttl_s", 86400.0)),
        max_entries=int(raw.get("max_entries", 10000)),
        semantic_threshold=float(raw.get("semantic_threshold", 0.78)),
        embedding_model=str(sweep.get("embedding_model", "all-MiniLM-L6-v2")),
    )


def _parse_router(root: Path, cfg: dict[str, Any]) -> RouterConfig:
    raw = cfg.get("router") or {}
    sweep = cfg.get("sweep") or {}
    if not raw:
        return RouterConfig()
    return RouterConfig(
        active=str(raw.get("active", "rule")),
        local_model=str(raw.get("local_model", "llama3.2:3b")),
        hosted_model=str(raw.get("hosted_model", "openai/gpt-oss-120b")),
        min_numbers=int(raw.get("min_numbers", 2)),
        max_prompt_chars=int(raw.get("max_prompt_chars", 400)),
        keywords=tuple(str(kw) for kw in (raw.get("keywords") or [])),
        model_path=_resolve_path(
            root, str(raw.get("model_path", "data/router_model.joblib"))
        ),
        embedding_model=str(sweep.get("embedding_model", "all-MiniLM-L6-v2")),
    )


def _parse_judge(root: Path, cfg: dict[str, Any]) -> JudgeConfig:
    raw = cfg.get("judge") or {}
    if not raw:
        return JudgeConfig()
    return JudgeConfig(
        model=str(raw.get("model", "gemini-3.5-flash-lite")),
        temperature=float(raw.get("temperature", 0.0)),
        rpm=int(raw.get("rpm", 12)),
        daily_call_budget=int(raw.get("daily_call_budget", 450)),
        sample_size=int(raw.get("sample_size", 150)),
        human_sample_size=int(raw.get("human_sample_size", 30)),
        max_output_tokens=int(raw.get("max_output_tokens", 400)),
        results_dir=_resolve_path(
            root, str(raw.get("results_dir", "results/judge"))
        ),
        runs_dir=_resolve_path(root, str(raw.get("runs_dir", "results/runs"))),
        bootstrap_resamples=int(raw.get("bootstrap_resamples", 1000)),
    )


def _parse_reliability(cfg: dict[str, Any]) -> ReliabilityConfig:
    raw = cfg.get("reliability") or {}
    if not raw:
        return ReliabilityConfig()
    retry_raw = raw.get("retry") or {}
    breaker_raw = raw.get("breaker") or {}
    fallbacks_raw = raw.get("fallbacks") or {}
    fallbacks = {
        str(src): str(dst)
        for src, dst in fallbacks_raw.items()
        if dst is not None and str(dst).strip()
    }
    return ReliabilityConfig(
        fallback_on_rate_limit=bool(raw.get("fallback_on_rate_limit", True)),
        retry=RetryConfig(
            max_attempts=int(retry_raw.get("max_attempts", 3)),
            base_delay_s=float(retry_raw.get("base_delay_s", 0.5)),
            max_delay_s=float(retry_raw.get("max_delay_s", 8.0)),
            jitter=bool(retry_raw.get("jitter", True)),
            max_retry_after_s=float(retry_raw.get("max_retry_after_s", 20.0)),
        ),
        breaker=BreakerConfig(
            failure_threshold=int(breaker_raw.get("failure_threshold", 5)),
            window_s=float(breaker_raw.get("window_s", 30.0)),
            cooldown_s=float(breaker_raw.get("cooldown_s", 20.0)),
            half_open_max_calls=int(breaker_raw.get("half_open_max_calls", 1)),
        ),
        fallbacks=fallbacks,
    )


def _is_key_id_hash(value: str) -> bool:
    return len(value) == 12 and all(ch in "0123456789abcdef" for ch in value)


def _parse_key_limit(raw: dict[str, Any], base: KeyLimitConfig | None = None) -> KeyLimitConfig:
    ref = base or KeyLimitConfig()
    action = str(raw.get("on_budget_exceeded", ref.on_budget_exceeded)).strip().lower()
    if action not in ("reject", "local"):
        raise ValueError(
            f"Invalid on_budget_exceeded '{action}'. Allowed: reject, local"
        )
    return KeyLimitConfig(
        rpm=max(1, int(raw.get("rpm", ref.rpm))),
        daily_budget_usd=max(0.0, float(raw.get("daily_budget_usd", ref.daily_budget_usd))),
        on_budget_exceeded=action,
    )


def _parse_keys(cfg: dict[str, Any], api_keys: frozenset[str]) -> KeysConfig:
    raw = cfg.get("keys") or {}
    if not raw:
        return KeysConfig()
    default_cfg = _parse_key_limit(raw.get("default") or {})
    overrides: dict[str, KeyLimitConfig] = {}
    for raw_key, spec in (raw.get("overrides") or {}).items():
        ident = str(raw_key).strip()
        if not ident:
            continue
        # Hash raw keys on load so raw secrets are never retained or logged.
        if ident in api_keys or not _is_key_id_hash(ident):
            key_id = hash_api_key(ident)
        else:
            key_id = ident
        overrides[key_id] = _parse_key_limit(spec or {}, base=default_cfg)
    return KeysConfig(default=default_cfg, overrides=overrides)


def load_settings(
    config_path: Path | None = None, env_path: Path | None = None
) -> Settings:
    """Load gateway YAML settings and environment variables."""
    root = Path(__file__).resolve().parent.parent.parent
    load_dotenv(env_path or (root / ".env"), override=False)

    cfg = _load_yaml(config_path or (root / "configs" / "settings.yaml"))
    gw = cfg["gateway"]
    api_keys = parse_api_keys(os.environ.get("GATEWAY_API_KEYS", ""))
    groq_api_key = os.environ.get("GROQ_API_KEY", "").strip()
    gemini_api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    models = _parse_models(cfg.get("models") or {})
    cache = _parse_cache(root, cfg)
    router = _parse_router(root, cfg)
    judge = _parse_judge(root, cfg)
    reliability = _parse_reliability(cfg)
    keys = _parse_keys(cfg, api_keys)

    return Settings(
        root_dir=root,
        ollama_base_url=str(gw["ollama_base_url"]).rstrip("/"),
        groq_base_url=str(gw["groq_base_url"]).rstrip("/"),
        groq_timeout_s=float(gw["groq_timeout_s"]),
        default_local_model=str(gw["default_local_model"]),
        request_timeout_s=float(gw["request_timeout_s"]),
        db_path=_resolve_path(root, str(gw["db_path"])),
        pricing_path=_resolve_path(root, str(gw["pricing_path"])),
        api_keys=api_keys,
        groq_api_key=groq_api_key,
        gemini_api_key=gemini_api_key,
        models=models,
        cache=cache,
        router=router,
        judge=judge,
        reliability=reliability,
        keys=keys,
    )
