import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

import httpx

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


class JudgeClientError(Exception):
    """Raised when a Gemini judge API call fails."""


@dataclass(frozen=True)
class JudgeResponse:
    """Text output and token usage from a Gemini generateContent call."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class _RpmPacer:
    def __init__(
        self,
        rpm: int,
        window_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.rpm = rpm
        self.window_s = window_s
        self.clock = clock
        self.sleeper = sleeper
        self._timestamps: deque[float] = deque()

    def wait_if_needed(self) -> None:
        """Sleep until sending another call fits within the RPM window."""
        if self.rpm <= 0:
            return
        while True:
            now = self.clock()
            cutoff = now - self.window_s
            while self._timestamps and self._timestamps[0] <= cutoff:
                self._timestamps.popleft()
            if len(self._timestamps) < self.rpm:
                return
            wait_s = max(0.01, (self._timestamps[0] + self.window_s) - now)
            self.sleeper(wait_s)

    def record(self) -> None:
        """Record a request timestamp in the sliding window."""
        self._timestamps.append(self.clock())


def _parse_retry_after(raw: str | None) -> float | None:
    if not raw:
        return None
    try:
        value = float(raw.strip())
    except ValueError:
        return None
    return value if value >= 0.0 else None


class GeminiJudgeClient:
    """Synchronous Gemini generateContent client with RPM pacing and backoff retries."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        temperature: float = 0.0,
        max_output_tokens: int = 400,
        rpm: int = 12,
        max_tries: int = 4,
        base_backoff_s: float = 2.0,
        timeout_s: float = 60.0,
        base_url: str = GEMINI_BASE_URL,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        """Initialize the Gemini judge client without exposing the API key."""
        if not api_key or not api_key.strip():
            raise JudgeClientError("GEMINI_API_KEY is missing or empty")
        self.api_key = api_key.strip()
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.max_tries = max_tries
        self.base_backoff_s = base_backoff_s
        self.timeout_s = timeout_s
        self.base_url = base_url.rstrip("/")
        self.transport = transport
        self.sleeper = sleeper
        self._pacer = _RpmPacer(rpm=rpm, clock=clock, sleeper=sleeper)

    def generate_json(self, prompt: str) -> JudgeResponse:
        """Send a prompt to Gemini generateContent in JSON mode with retries."""
        endpoint = f"/models/{self.model}:generateContent"
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_output_tokens,
                "responseMimeType": "application/json",
            },
        }

        last_error = "Gemini judge request failed"
        with httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout_s,
            transport=self.transport,
        ) as client:
            for attempt in range(self.max_tries):
                self._pacer.wait_if_needed()
                self._pacer.record()
                try:
                    response = client.post(endpoint, json=payload, headers=headers)
                except httpx.HTTPError as exc:
                    last_error = f"Transport error: {exc}"
                    if attempt + 1 < self.max_tries:
                        self.sleeper(self.base_backoff_s * (2**attempt))
                        continue
                    raise JudgeClientError(last_error) from exc

                status = response.status_code
                if status == 429 or 500 <= status < 600:
                    last_error = f"HTTP {status} from Gemini API"
                    if attempt + 1 < self.max_tries:
                        retry_after = _parse_retry_after(
                            response.headers.get("Retry-After")
                        )
                        wait_s = (
                            retry_after
                            if retry_after is not None
                            else self.base_backoff_s * (2**attempt)
                        )
                        self.sleeper(wait_s)
                        continue
                    raise JudgeClientError(last_error)

                if status >= 400:
                    raise JudgeClientError(
                        f"Gemini API rejected request with HTTP {status}"
                    )

                try:
                    data = response.json()
                except ValueError as exc:
                    raise JudgeClientError("Gemini response was not valid JSON") from exc

                return self._parse_response(data)

        raise JudgeClientError(last_error)

    @staticmethod
    def _parse_response(data: dict) -> JudgeResponse:
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise JudgeClientError("Gemini response missing candidates")

        content = candidates[0].get("content") or {}
        parts = content.get("parts") or []
        text = "".join(
            str(part.get("text", "")) for part in parts if isinstance(part, dict)
        ).strip()
        if not text:
            raise JudgeClientError("Gemini response missing text content")

        usage = data.get("usageMetadata") or {}
        prompt_tokens = int(usage.get("promptTokenCount", 0))
        completion_tokens = int(usage.get("candidatesTokenCount", 0))
        total_tokens = int(
            usage.get("totalTokenCount", prompt_tokens + completion_tokens)
        )
        return JudgeResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )
