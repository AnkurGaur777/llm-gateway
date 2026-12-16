import asyncio
import inspect
import random
import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Any, Callable, Literal

import httpx

from .providers.base import Provider, ProviderError, ProviderResult, RateLimitError

BreakerState = Literal["closed", "open", "half_open"]


class CircuitOpenError(Exception):
    """Raised when a circuit breaker blocks a call while open."""


class ProviderUnavailableError(Exception):
    """Raised when a resilient provider exhausts retries or hits an open breaker."""

    def __init__(
        self,
        message: str,
        model: str,
        attempts: int,
        circuit_open: bool = False,
        cause: Exception | None = None,
    ) -> None:
        """Initialize unavailable error with attempt count and breaker flag."""
        super().__init__(message)
        self.model = model
        self.attempts = attempts
        self.circuit_open = circuit_open
        self.cause = cause


def is_retryable_error(exc: Exception) -> bool:
    """Return True for transient network, timeout, 5xx, and rate-limit errors."""
    if isinstance(exc, RateLimitError):
        return True
    if isinstance(exc, ProviderError):
        return exc.retryable
    if isinstance(
        exc, (httpx.TimeoutException, httpx.ConnectError, httpx.TransportError)
    ):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return code == 429 or 500 <= code < 600
    return False


class RetryPolicy:
    """Exponential backoff retry policy with full jitter and Retry-After capping."""

    def __init__(
        self,
        max_attempts: int = 3,
        base_delay_s: float = 0.5,
        max_delay_s: float = 8.0,
        jitter: bool = True,
        max_retry_after_s: float = 20.0,
        sleeper: Callable[[float], Any] = asyncio.sleep,
        rng: Callable[[], float] = random.random,
    ) -> None:
        """Initialize retry parameters and injectable sleep/random helpers."""
        self.max_attempts = max(1, max_attempts)
        self.base_delay_s = base_delay_s
        self.max_delay_s = max_delay_s
        self.jitter = jitter
        self.max_retry_after_s = max_retry_after_s
        self.sleeper = sleeper
        self.rng = rng

    def compute_delay(self, attempt_index: int, exc: Exception) -> float | None:
        """Return wait seconds before next attempt, or None to stop immediately."""
        if isinstance(exc, RateLimitError) and exc.retry_after_s is not None:
            if exc.retry_after_s > self.max_retry_after_s:
                return None
            return max(0.0, float(exc.retry_after_s))

        cap = min(self.max_delay_s, self.base_delay_s * (2**attempt_index))
        if self.jitter:
            return max(0.0, self.rng() * cap)
        return max(0.0, cap)

    async def sleep(self, delay_s: float) -> None:
        """Await or call the configured sleep function."""
        res = self.sleeper(delay_s)
        if inspect.isawaitable(res):
            await res


class CircuitBreaker:
    """Sliding-window circuit breaker with closed, open, and half-open states."""

    def __init__(
        self,
        failure_threshold: int = 5,
        window_s: float = 30.0,
        cooldown_s: float = 20.0,
        half_open_max_calls: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Initialize breaker thresholds and injectable monotonic clock."""
        self.failure_threshold = failure_threshold
        self.window_s = window_s
        self.cooldown_s = cooldown_s
        self.half_open_max_calls = half_open_max_calls
        self.clock = clock
        self._state: BreakerState = "closed"
        self._failures: deque[float] = deque()
        self._opened_at: float | None = None
        self._half_open_in_flight = 0
        self.fail_fast_rejections = 0

    @property
    def state(self) -> BreakerState:
        """Return the current breaker state, transitioning open to half_open on cooldown."""
        if (
            self._state == "open"
            and self._opened_at is not None
            and (self.clock() - self._opened_at) >= self.cooldown_s
        ):
            self._state = "half_open"
            self._half_open_in_flight = 0
        return self._state

    def before_call(self) -> None:
        """Check whether a call is allowed, raising CircuitOpenError when blocked."""
        current = self.state
        if current == "open":
            self.fail_fast_rejections += 1
            raise CircuitOpenError("Circuit breaker is open")
        if current == "half_open":
            if self._half_open_in_flight >= self.half_open_max_calls:
                self.fail_fast_rejections += 1
                raise CircuitOpenError("Circuit breaker half-open probe limit reached")
            self._half_open_in_flight += 1

    def record_success(self) -> None:
        """Record a successful call, closing the breaker if it was half-open."""
        if self._state == "half_open":
            self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
            self._state = "closed"
            self._failures.clear()
            self._opened_at = None

    def record_failure(self, retryable: bool) -> None:
        """Record a call failure; only retryable errors count toward opening."""
        was_half_open = self._state == "half_open"
        if was_half_open:
            self._half_open_in_flight = max(0, self._half_open_in_flight - 1)

        if not retryable:
            return

        now = self.clock()
        if was_half_open:
            self._state = "open"
            self._opened_at = now
            self._failures.clear()
            return

        self._failures.append(now)
        cutoff = now - self.window_s
        while self._failures and self._failures[0] <= cutoff:
            self._failures.popleft()

        if len(self._failures) >= self.failure_threshold:
            self._state = "open"
            self._opened_at = now
            self._failures.clear()


@dataclass(frozen=True)
class ResilientResult:
    """Provider result paired with the number of attempts executed."""

    result: ProviderResult
    attempts: int


class ResilientProvider:
    """Provider wrapper adding per-model circuit breakers and retry backoff."""

    def __init__(
        self,
        provider: Provider,
        retry_policy: RetryPolicy | None = None,
        breaker_factory: Callable[[], CircuitBreaker] | None = None,
    ) -> None:
        """Wrap an async Provider with per-model breakers and retry policy."""
        self.provider = provider
        self.retry_policy = retry_policy or RetryPolicy()
        self.breaker_factory = breaker_factory or CircuitBreaker
        self._breakers: dict[str, CircuitBreaker] = {}
        self.retries_by_model: Counter[str] = Counter()

    def get_breaker(self, model: str) -> CircuitBreaker:
        """Return or lazily initialize the CircuitBreaker for model."""
        breaker = self._breakers.get(model)
        if breaker is None:
            breaker = self.breaker_factory()
            self._breakers[model] = breaker
        return breaker

    async def chat_resilient(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ResilientResult:
        """Execute chat through the model's circuit breaker and retry policy."""
        breaker = self.get_breaker(model)
        try:
            breaker.before_call()
        except CircuitOpenError as exc:
            raise ProviderUnavailableError(
                f"Circuit breaker open for model '{model}'",
                model=model,
                attempts=0,
                circuit_open=True,
                cause=exc,
            ) from exc

        for attempt in range(1, self.retry_policy.max_attempts + 1):
            try:
                result = await self.provider.chat(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                breaker.record_success()
                return ResilientResult(result=result, attempts=attempt)
            except Exception as exc:
                retryable = is_retryable_error(exc)
                if not retryable:
                    breaker.record_failure(retryable=False)
                    raise ProviderUnavailableError(
                        str(exc),
                        model=model,
                        attempts=attempt,
                        circuit_open=False,
                        cause=exc,
                    ) from exc

                # A failed half-open probe reopens immediately without further retries.
                if breaker.state == "half_open":
                    breaker.record_failure(retryable=True)
                    raise ProviderUnavailableError(
                        str(exc),
                        model=model,
                        attempts=attempt,
                        circuit_open=False,
                        cause=exc,
                    ) from exc

                if attempt >= self.retry_policy.max_attempts:
                    breaker.record_failure(retryable=True)
                    raise ProviderUnavailableError(
                        str(exc),
                        model=model,
                        attempts=attempt,
                        circuit_open=False,
                        cause=exc,
                    ) from exc

                delay = self.retry_policy.compute_delay(attempt - 1, exc)
                if delay is None:
                    breaker.record_failure(retryable=True)
                    raise ProviderUnavailableError(
                        str(exc),
                        model=model,
                        attempts=attempt,
                        circuit_open=False,
                        cause=exc,
                    ) from exc

                self.retries_by_model[model] += 1
                await self.retry_policy.sleep(delay)

        raise ProviderUnavailableError(
            f"Provider failed for model '{model}'",
            model=model,
            attempts=self.retry_policy.max_attempts,
            circuit_open=False,
        )

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ProviderResult:
        """Implement Provider.chat by delegating to chat_resilient."""
        res = await self.chat_resilient(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return res.result
