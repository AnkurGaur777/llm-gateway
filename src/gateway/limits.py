import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable

from .store import RequestStore


class TokenBucket:
    """In-memory per-key token bucket rate limiter with injectable clock."""

    def __init__(
        self,
        rpm: int,
        clock: Callable[[], float] | None = None,
    ) -> None:
        """Initialize bucket with capacity equal to rpm and full starting tokens."""
        self.rpm = max(1, int(rpm))
        self.capacity = float(self.rpm)
        self.refill_rate = self.capacity / 60.0
        self.clock = clock or time.monotonic
        self._tokens = self.capacity
        self._last_refill = float(self.clock())

    def _refill(self) -> None:
        now = float(self.clock())
        elapsed = max(0.0, now - self._last_refill)
        if elapsed > 0.0:
            self._tokens = min(
                self.capacity, self._tokens + elapsed * self.refill_rate
            )
            self._last_refill = now

    def consume(self, cost: float = 1.0) -> tuple[bool, int, int]:
        """Attempt to consume tokens, returning (allowed, remaining, retry_after_s)."""
        self._refill()
        if self._tokens >= cost:
            self._tokens -= cost
            return True, int(math.floor(self._tokens + 1e-12)), 0
        deficit = cost - self._tokens
        wait_s = deficit / self.refill_rate
        retry_after_s = max(1, math.ceil(wait_s - 1e-12))
        return False, 0, retry_after_s

    def remaining(self) -> float:
        """Return current tokens available without consuming any."""
        self._refill()
        return round(self._tokens, 4)


class RateLimiter:
    """Manages per-key token buckets using an injectable monotonic clock."""

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        """Initialize rate limiter with optional clock override."""
        self.clock = clock or time.monotonic
        self._buckets: dict[str, TokenBucket] = {}

    def _bucket(self, api_key_id: str, rpm: int) -> TokenBucket:
        bucket = self._buckets.get(api_key_id)
        if bucket is None or bucket.rpm != rpm:
            bucket = TokenBucket(rpm=rpm, clock=self.clock)
            self._buckets[api_key_id] = bucket
        return bucket

    def consume(self, api_key_id: str, rpm: int) -> tuple[bool, int, int]:
        """Consume one request token for api_key_id."""
        return self._bucket(api_key_id, rpm).consume(1.0)

    def remaining(self, api_key_id: str, rpm: int) -> float:
        """Return current remaining tokens for api_key_id without consuming."""
        return self._bucket(api_key_id, rpm).remaining()


def utc_day_bounds(ts_s: float) -> tuple[str, str, str, str, int]:
    """Return (day_key, day_start, next_day_start, resets_at_iso, seconds_until_reset)."""
    dt = datetime.fromtimestamp(ts_s, tz=timezone.utc)
    day_key = dt.strftime("%Y-%m-%d")
    day_start = f"{day_key}T00:00:00"
    next_midnight = datetime(dt.year, dt.month, dt.day, tzinfo=timezone.utc) + timedelta(
        days=1
    )
    next_day_start = next_midnight.strftime("%Y-%m-%dT00:00:00")
    resets_at = next_midnight.isoformat()
    seconds_until = max(1, math.ceil((next_midnight.timestamp() - ts_s) - 1e-12))
    return day_key, day_start, next_day_start, resets_at, seconds_until


@dataclass
class DailyCounters:
    """In-memory UTC-day counters and spend for a single hashed API key."""

    completed_requests: int = 0
    spent_usd: float = 0.0
    cache_hits: int = 0
    downgrades: int = 0
    rejected: int = 0


class DailyUsageTracker:
    """Caches UTC-day per-key spend and counts in memory, backed by SQLite."""

    def __init__(
        self,
        store: RequestStore,
        clock: Callable[[], float] | None = None,
    ) -> None:
        """Initialize daily tracker with SQLite store and optional UTC clock."""
        self.store = store
        self.clock = clock or time.time
        self._loaded_day: str | None = None
        self._counters: dict[str, DailyCounters] = {}

    def now_iso(self) -> str:
        """Return current UTC timestamp in ISO-8601 format from the tracker clock."""
        return datetime.fromtimestamp(float(self.clock()), tz=timezone.utc).isoformat()

    def refresh(self) -> None:
        """Reload current UTC-day totals for all keys from SQLite."""
        day_key, day_start, next_day_start, _, _ = utc_day_bounds(float(self.clock()))
        rows = self.store.fetch_daily_key_summary(day_start, next_day_start)
        self._counters = {
            key_id: DailyCounters(
                completed_requests=int(vals["completed_requests"]),
                spent_usd=float(vals["spent_usd"]),
                cache_hits=int(vals["cache_hits"]),
                downgrades=int(vals["downgrades"]),
                rejected=int(vals["rejected"]),
            )
            for key_id, vals in rows.items()
        }
        self._loaded_day = day_key

    def _ensure_day(self) -> None:
        day_key, _, _, _, _ = utc_day_bounds(float(self.clock()))
        if self._loaded_day != day_key:
            self.refresh()

    def get(self, api_key_id: str) -> DailyCounters:
        """Return today's cached counters for api_key_id, refreshing at UTC midnight."""
        self._ensure_day()
        return self._counters.get(api_key_id, DailyCounters())

    def record_completion(
        self,
        api_key_id: str,
        cost_usd: float,
        is_cache_hit: bool,
        is_downgrade: bool,
    ) -> None:
        """Increment today's in-memory spend and request counters after completion."""
        self._ensure_day()
        entry = self._counters.setdefault(api_key_id, DailyCounters())
        entry.completed_requests += 1
        entry.spent_usd += float(cost_usd)
        if is_cache_hit:
            entry.cache_hits += 1
        if is_downgrade:
            entry.downgrades += 1

    def record_rejection(self, api_key_id: str) -> None:
        """Increment today's in-memory rejected counter after a 429 rejection."""
        self._ensure_day()
        entry = self._counters.setdefault(api_key_id, DailyCounters())
        entry.rejected += 1

    def resets_at_and_wait(self) -> tuple[str, int]:
        """Return (resets_at_utc_iso, seconds_until_utc_midnight)."""
        _, _, _, resets_at, wait_s = utc_day_bounds(float(self.clock()))
        return resets_at, wait_s
