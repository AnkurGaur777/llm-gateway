import argparse
import asyncio
import contextlib
import csv
import json
import logging
import random
import shutil
import sys
import uuid
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from eval.score import percentile
from gateway.app import create_app
from gateway.config import (
    BreakerConfig,
    CacheConfig,
    ReliabilityConfig,
    RetryConfig,
    Settings,
    load_settings,
)
from gateway.providers.base import ProviderError, ProviderResult, RateLimitError
from gateway.reliability import CircuitBreaker, ResilientProvider, RetryPolicy

SCENARIOS = (
    "healthy",
    "hard_outage",
    "flaky_30",
    "rate_limit_storm",
    "slow_provider",
    "outage_and_recovery",
)

_CSV_FIELDS = [
    "scenario",
    "mode",
    "requests",
    "success_rate",
    "fallback_rate",
    "error_rate_429",
    "error_rate_502",
    "error_rate_503",
    "mean_attempts",
    "p50_latency_ms",
    "p95_latency_ms",
    "hosted_provider_calls",
    "fail_fast_rejections",
    "requests_to_open",
    "requests_to_recover",
    "seconds_to_recover",
    "wasted_probes",
]

_SENSITIVITY_FIELDS = [
    "window_s",
    "requests_to_open",
    "hosted_provider_calls",
    "fail_fast_rejections",
    "wasted_probes",
    "seconds_to_recover",
    "p95_latency_ms",
]

_SILENCED_LOGGERS = (
    "gateway",
    "uvicorn",
    "uvicorn.error",
    "uvicorn.access",
    "httpx",
    "httpcore",
)


@contextlib.contextmanager
def _silenced_loggers(
    names: tuple[str, ...] = _SILENCED_LOGGERS,
) -> Iterator[None]:
    """Temporarily raise logger levels to suppress noisy logs and restore them after."""
    saved: list[tuple[logging.Logger, int]] = []
    for name in names:
        logger = logging.getLogger(name)
        saved.append((logger, logger.level))
        logger.setLevel(logging.CRITICAL + 1)
    try:
        yield
    finally:
        for logger, level in saved:
            logger.setLevel(level)


class VirtualClock:
    """Deterministic monotonic virtual clock for offline simulations."""

    def __init__(self, start_s: float = 0.0) -> None:
        """Initialize the virtual clock at start_s seconds."""
        self._now = float(start_s)

    def now(self) -> float:
        """Return current virtual time in seconds."""
        return self._now

    def advance(self, seconds: float) -> None:
        """Advance virtual time forward by seconds."""
        if seconds > 0.0:
            self._now += float(seconds)


class FakeHostedProvider:
    """Seeded fault-injecting provider advancing a virtual clock."""

    def __init__(
        self,
        scenario: str,
        total_requests: int,
        clock: VirtualClock,
        rng: random.Random,
        timeout_s: float = 60.0,
        hosted_latency_ms: float = 1800.0,
        fault_latency_ms: float = 50.0,
        event_sink: list[dict[str, Any]] | None = None,
    ) -> None:
        """Initialize scenario faults, virtual clock, provider timeout, and event sink."""
        self.scenario = scenario
        self.total_requests = total_requests
        self.clock = clock
        self.rng = rng
        self.timeout_s = timeout_s
        self.hosted_latency_ms = hosted_latency_ms
        self.fault_latency_ms = fault_latency_ms
        self.event_sink = event_sink
        self.calls = 0
        self.current_request_index = 0
        self.next_is_half_open_probe = False

    def _jitter_s(self, base_ms: float, spread: float = 0.10) -> float:
        factor = self.rng.uniform(1.0 - spread, 1.0 + spread)
        return (base_ms * factor) / 1000.0

    def _in_outage_window(self) -> bool:
        start = self.total_requests // 3
        end = (2 * self.total_requests) // 3
        return start <= self.current_request_index < end

    def _emit(self, kind: str, detail: str = "") -> None:
        if self.event_sink is not None:
            self.event_sink.append(
                {
                    "kind": kind,
                    "time_s": round(self.clock.now(), 4),
                    "detail": detail,
                }
            )

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ProviderResult:
        """Advance the virtual clock and simulate healthy or faulty responses."""
        self.calls += 1
        call_kind = "half_open_probe" if self.next_is_half_open_probe else "hosted_call"
        self.next_is_half_open_probe = False
        self._emit(call_kind, model)

        if self.scenario == "hard_outage":
            self.clock.advance(self._jitter_s(self.fault_latency_ms))
            self._emit("hosted_failure", "503")
            raise ProviderError("Simulated 503 outage", status_code=503)

        if self.scenario == "flaky_30" and self.rng.random() < 0.30:
            self.clock.advance(self._jitter_s(self.fault_latency_ms))
            self._emit("hosted_failure", "503")
            raise ProviderError("Simulated flaky 503", status_code=503)

        if self.scenario == "rate_limit_storm":
            self.clock.advance(self._jitter_s(self.fault_latency_ms))
            self._emit("hosted_failure", "429")
            raise RateLimitError("Simulated 429 storm", retry_after_s=60.0)

        if self.scenario == "slow_provider":
            self.clock.advance(self.timeout_s)
            self._emit("hosted_failure", "timeout")
            raise ProviderError("Simulated timeout", retryable=True)

        if self.scenario == "outage_and_recovery" and self._in_outage_window():
            self.clock.advance(self._jitter_s(self.fault_latency_ms))
            self._emit("hosted_failure", "503")
            raise ProviderError("Simulated mid-run 503 outage", status_code=503)

        delay_s = self._jitter_s(self.hosted_latency_ms)
        self.clock.advance(delay_s)
        self._emit("hosted_success", "200")
        return ProviderResult(
            text="Hosted response",
            prompt_tokens=100,
            completion_tokens=50,
            latency_ms=delay_s * 1000.0,
            finish_reason="stop",
        )


class FakeLocalProvider:
    """Seeded local fallback provider advancing a virtual clock."""

    def __init__(
        self,
        clock: VirtualClock,
        rng: random.Random,
        local_latency_ms: float = 7000.0,
        event_sink: list[dict[str, Any]] | None = None,
    ) -> None:
        """Initialize simulated local latency parameters, virtual clock, and event sink."""
        self.clock = clock
        self.rng = rng
        self.local_latency_ms = local_latency_ms
        self.event_sink = event_sink
        self.calls = 0

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ProviderResult:
        """Advance the virtual clock by local latency and return a completion."""
        self.calls += 1
        if self.event_sink is not None:
            self.event_sink.append(
                {
                    "kind": "fallback_call",
                    "time_s": round(self.clock.now(), 4),
                    "detail": model,
                }
            )
        delay_s = (self.local_latency_ms * self.rng.uniform(0.90, 1.10)) / 1000.0
        self.clock.advance(delay_s)
        if self.event_sink is not None:
            self.event_sink.append(
                {
                    "kind": "fallback_success",
                    "time_s": round(self.clock.now(), 4),
                    "detail": "200",
                }
            )
        return ProviderResult(
            text="Local fallback response",
            prompt_tokens=80,
            completion_tokens=40,
            latency_ms=delay_s * 1000.0,
            finish_reason="stop",
        )


def _mode_settings(
    base_settings: Settings, db_path: Path, mode: str
) -> Settings:
    if mode == "baseline":
        reliability = ReliabilityConfig(
            fallback_on_rate_limit=False,
            retry=RetryConfig(
                max_attempts=1,
                base_delay_s=0.0,
                max_delay_s=0.0,
                jitter=False,
                max_retry_after_s=0.0,
            ),
            breaker=BreakerConfig(
                failure_threshold=10**9,
                window_s=1.0,
                cooldown_s=1.0,
                half_open_max_calls=1,
            ),
            fallbacks={},
        )
    else:
        reliability = replace(
            base_settings.reliability,
            fallbacks=dict(base_settings.reliability.fallbacks),
        )

    return replace(
        base_settings,
        db_path=db_path,
        api_keys=frozenset({"fault-test-key"}),
        cache=CacheConfig(enabled=False),
        reliability=reliability,
    )


def _build_resilient_pair(
    local_provider: FakeLocalProvider,
    hosted_provider: FakeHostedProvider,
    app_settings: Settings,
    vclock: VirtualClock,
    retry_rng: random.Random,
    event_sink: list[dict[str, Any]],
) -> tuple[ResilientProvider, ResilientProvider]:
    r = app_settings.reliability.retry
    b = app_settings.reliability.breaker

    def _sleep_and_log(seconds: float) -> None:
        vclock.advance(seconds)
        event_sink.append(
            {
                "kind": "retry_backoff",
                "time_s": round(vclock.now(), 4),
                "detail": f"wait={seconds:.4f}s",
            }
        )

    def _make_retry() -> RetryPolicy:
        return RetryPolicy(
            max_attempts=r.max_attempts,
            base_delay_s=r.base_delay_s,
            max_delay_s=r.max_delay_s,
            jitter=r.jitter,
            max_retry_after_s=r.max_retry_after_s,
            sleeper=_sleep_and_log,
            rng=retry_rng.random,
        )

    def _make_breaker() -> CircuitBreaker:
        return CircuitBreaker(
            failure_threshold=b.failure_threshold,
            window_s=b.window_s,
            cooldown_s=b.cooldown_s,
            half_open_max_calls=b.half_open_max_calls,
            clock=vclock.now,
        )

    res_local = ResilientProvider(
        provider=local_provider,
        retry_policy=_make_retry(),
        breaker_factory=_make_breaker,
    )
    res_hosted = ResilientProvider(
        provider=hosted_provider,
        retry_policy=_make_retry(),
        breaker_factory=_make_breaker,
    )
    return res_local, res_hosted


def _summarize_timeline(
    scenario: str,
    mode: str,
    requests: int,
    timeline: list[dict[str, Any]],
) -> dict[str, Any]:
    outage_start = requests // 3
    recovery_start = (2 * requests) // 3
    by_idx = {int(entry["request_index"]): entry for entry in timeline}

    status_counts: Counter[int] = Counter()
    fallback_count = 0
    total_attempts = 0
    latencies_ms: list[float] = []
    hosted_provider_calls = 0
    fail_fast_rejections = 0
    breaker_opened_at_idx: int | None = None
    recovered_at_idx: int | None = None
    wasted_probes_count = 0

    for entry in timeline:
        idx = int(entry["request_index"])
        status_code = int(entry["status_code"])
        route = str(entry["route"])
        status_counts[status_code] += 1
        total_attempts += int(entry["attempts"])
        latencies_ms.append((float(entry["end_s"]) - float(entry["start_s"])) * 1000.0)
        if route == "fallback":
            fallback_count += 1

        has_rejection = False
        has_probe = False
        has_hosted_failure = False
        for ev in entry["events"]:
            if ev["kind"] in ("hosted_call", "half_open_probe"):
                hosted_provider_calls += 1
                if ev["kind"] == "half_open_probe":
                    has_probe = True
            elif ev["kind"] == "fail_fast_rejection":
                fail_fast_rejections += 1
                has_rejection = True
            elif ev["kind"] == "hosted_failure":
                has_hosted_failure = True

        if (
            scenario == "outage_and_recovery"
            and outage_start <= idx < recovery_start
            and has_probe
            and has_hosted_failure
        ):
            wasted_probes_count += 1

        if (
            scenario == "outage_and_recovery"
            and idx >= outage_start
            and breaker_opened_at_idx is None
            and (entry["breaker_after"] == "open" or has_rejection)
        ):
            breaker_opened_at_idx = idx

        if (
            scenario == "outage_and_recovery"
            and idx >= recovery_start
            and recovered_at_idx is None
            and status_code == 200
            and route == "hosted"
        ):
            recovered_at_idx = idx

    success_count = sum(cnt for code, cnt in status_counts.items() if 200 <= code < 300)
    if scenario == "outage_and_recovery":
        # 1-based count from the first request of each phase (outage_start / recovery_start).
        requests_to_open = (
            (breaker_opened_at_idx - outage_start + 1)
            if breaker_opened_at_idx is not None
            else None
        )
        if breaker_opened_at_idx is not None and recovered_at_idx is not None:
            requests_to_recover = recovered_at_idx - recovery_start + 1
            heal_start_s = float(by_idx[recovery_start]["start_s"])
            recover_end_s = float(by_idx[recovered_at_idx]["end_s"])
            seconds_to_recover: float | None = round(recover_end_s - heal_start_s, 4)
        else:
            requests_to_recover = None
            seconds_to_recover = None
        wasted_probes: int | None = wasted_probes_count
    else:
        requests_to_open = None
        requests_to_recover = None
        seconds_to_recover = None
        wasted_probes = None

    return {
        "scenario": scenario,
        "mode": mode,
        "requests": requests,
        "success_rate": round(success_count / requests, 6) if requests else 0.0,
        "fallback_rate": round(fallback_count / requests, 6) if requests else 0.0,
        "error_rate_429": round(status_counts[429] / requests, 6) if requests else 0.0,
        "error_rate_502": round(status_counts[502] / requests, 6) if requests else 0.0,
        "error_rate_503": round(status_counts[503] / requests, 6) if requests else 0.0,
        "mean_attempts": round(total_attempts / requests, 4) if requests else 0.0,
        "p50_latency_ms": round(percentile(latencies_ms, 50.0), 2),
        "p95_latency_ms": round(percentile(latencies_ms, 95.0), 2),
        "hosted_provider_calls": hosted_provider_calls,
        "fail_fast_rejections": fail_fast_rejections,
        "requests_to_open": requests_to_open,
        "requests_to_recover": requests_to_recover,
        "seconds_to_recover": seconds_to_recover,
        "wasted_probes": wasted_probes,
    }


async def _run_scenario_timeline_async(
    scenario: str,
    mode: str,
    requests: int,
    seed: int,
    base_settings: Settings,
    fault_cfg: dict[str, Any],
    db_path: Path,
) -> list[dict[str, Any]]:
    vclock = VirtualClock()
    provider_rng = random.Random(seed)
    retry_rng = random.Random(seed + 1)
    request_events: list[dict[str, Any]] = []

    hosted_provider = FakeHostedProvider(
        scenario=scenario,
        total_requests=requests,
        clock=vclock,
        rng=provider_rng,
        timeout_s=base_settings.groq_timeout_s,
        hosted_latency_ms=float(fault_cfg["hosted_latency_ms"]),
        fault_latency_ms=float(fault_cfg["fault_latency_ms"]),
        event_sink=request_events,
    )
    local_provider = FakeLocalProvider(
        clock=vclock,
        rng=provider_rng,
        local_latency_ms=float(fault_cfg["local_latency_ms"]),
        event_sink=request_events,
    )
    app_settings = _mode_settings(base_settings, db_path, mode)
    res_local, res_hosted = _build_resilient_pair(
        local_provider=local_provider,
        hosted_provider=hosted_provider,
        app_settings=app_settings,
        vclock=vclock,
        retry_rng=retry_rng,
        event_sink=request_events,
    )
    app = create_app(
        settings=app_settings,
        providers={"ollama": res_local, "groq": res_hosted},
    )

    headers = {"Authorization": "Bearer fault-test-key"}
    timeline: list[dict[str, Any]] = []
    breaker = res_hosted.get_breaker("openai/gpt-oss-120b")

    with _silenced_loggers():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://gateway",
            ) as client:
                for idx in range(requests):
                    request_events.clear()
                    hosted_provider.current_request_index = idx
                    start_s = vclock.now()
                    breaker_before = breaker.state
                    prev_rejections = breaker.fail_fast_rejections
                    hosted_provider.next_is_half_open_probe = (
                        breaker_before == "half_open"
                    )

                    resp = await client.post(
                        "/v1/chat/completions",
                        headers=headers,
                        json={
                            "model": "openai/gpt-oss-120b",
                            "messages": [{"role": "user", "content": f"Prompt {idx}"}],
                        },
                    )
                    end_s = vclock.now()

                    if breaker.fail_fast_rejections > prev_rejections:
                        request_events.insert(
                            0,
                            {
                                "kind": "fail_fast_rejection",
                                "time_s": round(start_s, 4),
                                "detail": "circuit_open",
                            },
                        )

                    body = resp.json()
                    route = resp.headers.get("X-Route") or body.get("route", "")
                    attempts = int(
                        resp.headers.get("X-Attempts") or body.get("attempts", 1)
                    )
                    timeline.append(
                        {
                            "request_index": idx,
                            "start_s": round(start_s, 4),
                            "end_s": round(end_s, 4),
                            "breaker_before": breaker_before,
                            "events": list(request_events),
                            "status_code": resp.status_code,
                            "route": route,
                            "attempts": attempts,
                            "breaker_after": breaker.state,
                        }
                    )

    return timeline


def trace_scenario(
    scenario: str,
    mode: str,
    requests: int,
    seed: int,
    base_settings: Settings,
    fault_cfg: dict[str, Any],
    db_path: Path,
) -> list[dict[str, Any]]:
    """Return the per-request virtual-clock event timeline for one scenario and mode."""
    return asyncio.run(
        _run_scenario_timeline_async(
            scenario=scenario,
            mode=mode,
            requests=requests,
            seed=seed,
            base_settings=base_settings,
            fault_cfg=fault_cfg,
            db_path=db_path,
        )
    )


def _with_breaker_window(base_settings: Settings, window_s: float) -> Settings:
    breaker = replace(base_settings.reliability.breaker, window_s=float(window_s))
    reliability = replace(base_settings.reliability, breaker=breaker)
    return replace(base_settings, reliability=reliability)


def run_window_sensitivity(
    base_settings: Settings,
    fault_cfg: dict[str, Any],
    requests: int,
    seed: int,
    results_dir: Path,
    tmp_base: Path,
    windows_s: tuple[float, ...] = (30.0, 120.0),
) -> list[dict[str, Any]]:
    """Run outage_and_recovery across breaker window sizes and save sensitivity.csv."""
    tmp_base.mkdir(parents=True, exist_ok=True)
    run_tmp = tmp_base / f"sens_{uuid.uuid4().hex[:8]}"
    run_tmp.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    try:
        for window_s in windows_s:
            window_settings = _with_breaker_window(base_settings, window_s)
            db_path = run_tmp / f"sensitivity_{int(window_s)}.db"
            timeline = trace_scenario(
                scenario="outage_and_recovery",
                mode="reliable",
                requests=requests,
                seed=seed,
                base_settings=window_settings,
                fault_cfg=fault_cfg,
                db_path=db_path,
            )
            summary = _summarize_timeline(
                "outage_and_recovery", "reliable", requests, timeline
            )
            rows.append(
                {
                    "window_s": float(window_s),
                    "requests_to_open": summary["requests_to_open"],
                    "hosted_provider_calls": summary["hosted_provider_calls"],
                    "fail_fast_rejections": summary["fail_fast_rejections"],
                    "wasted_probes": summary["wasted_probes"],
                    "seconds_to_recover": summary["seconds_to_recover"],
                    "p95_latency_ms": summary["p95_latency_ms"],
                }
            )
    finally:
        shutil.rmtree(run_tmp, ignore_errors=True)
        if tmp_base.exists() and not any(tmp_base.iterdir()):
            tmp_base.rmdir()

    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "sensitivity.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_SENSITIVITY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def run_fault_injection(
    base_settings: Settings,
    fault_cfg: dict[str, Any],
    requests: int,
    seed: int,
    results_dir: Path,
    tmp_base: Path,
    out_name: str,
    scenarios: tuple[str, ...] = SCENARIOS,
) -> dict[str, Any]:
    """Run all fault scenarios on a virtual clock in both modes and save artifacts."""
    tmp_base.mkdir(parents=True, exist_ok=True)
    run_tmp = tmp_base / f"fault_{uuid.uuid4().hex[:8]}"
    run_tmp.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    try:
        for scenario in scenarios:
            for mode in ("reliable", "baseline"):
                db_path = run_tmp / f"{scenario}_{mode}.db"
                timeline = trace_scenario(
                    scenario=scenario,
                    mode=mode,
                    requests=requests,
                    seed=seed,
                    base_settings=base_settings,
                    fault_cfg=fault_cfg,
                    db_path=db_path,
                )
                rows.append(_summarize_timeline(scenario, mode, requests, timeline))
    finally:
        shutil.rmtree(run_tmp, ignore_errors=True)
        if tmp_base.exists() and not any(tmp_base.iterdir()):
            tmp_base.rmdir()

    report = {
        "out_name": out_name,
        "requests_per_scenario": requests,
        "seed": seed,
        "note": (
            "All latencies are simulated virtual time on a virtual clock; "
            "results show the behaviour of the gateway reliability logic, "
            "not real provider performance."
        ),
        "rows": rows,
    }
    save_outputs(report, results_dir, out_name)
    return report


def save_outputs(
    report: dict[str, Any], results_dir: Path, out_name: str
) -> tuple[Path, Path, Path]:
    """Write fault-injection JSON, CSV, and success/p95 bar plot."""
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"{out_name}.json"
    csv_path = results_dir / f"{out_name}.csv"
    plot_path = results_dir / f"{out_name}.png"

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")

    rows = report["rows"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    save_plot(rows, plot_path)
    return json_path, csv_path, plot_path


def save_plot(rows: list[dict[str, Any]], plot_path: Path) -> None:
    """Plot success rate and simulated p95 latency per scenario for both modes."""
    df = pd.DataFrame(rows)
    scenarios = list(dict.fromkeys(df["scenario"].tolist()))
    x = np.arange(len(scenarios))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
    for idx, mode in enumerate(("reliable", "baseline")):
        sub = df[df["mode"] == mode].set_index("scenario").reindex(scenarios)
        offset = -width / 2 if idx == 0 else width / 2
        axes[0].bar(x + offset, sub["success_rate"].astype(float), width, label=mode)
        axes[1].bar(
            x + offset, sub["p95_latency_ms"].astype(float), width, label=mode
        )

    axes[0].set_title("Success Rate (2xx)")
    axes[0].set_ylabel("Success Rate")
    axes[0].set_ylim(0.0, 1.08)

    axes[1].set_title("Simulated p95 Latency (ms)")
    axes[1].set_ylabel("p95 Latency (ms)")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios, rotation=25, ha="right")
        ax.grid(True, axis="y", linestyle=":", alpha=0.6)
        ax.legend()

    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def print_report(
    report: dict[str, Any],
    sensitivity_rows: list[dict[str, Any]] | None = None,
) -> None:
    """Print virtual-time note, scenario comparison table, and sensitivity table."""
    print(report["note"])
    df = pd.DataFrame(report["rows"]).astype(object).fillna("-")
    print()
    print(df.to_string(index=False))
    if sensitivity_rows:
        print("\nBreaker window sensitivity (outage_and_recovery, reliable):")
        sens_df = pd.DataFrame(sensitivity_rows).astype(object).fillna("-")
        print(sens_df.to_string(index=False))


def _load_raw_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _parse_args(
    default_requests: int,
    default_seed: int,
    default_window_s: float,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run offline virtual-clock fault-injection study."
    )
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--requests", type=int, default=default_requests)
    parser.add_argument("--seed", type=int, default=default_seed)
    parser.add_argument("--breaker-window-s", type=float, default=default_window_s)
    return parser.parse_args()


def main() -> None:
    """Load config, run virtual-clock fault-injection scenarios, and save outputs."""
    raw_cfg = _load_raw_yaml(_ROOT / "configs" / "settings.yaml")
    fault_cfg = raw_cfg["fault_injection"]
    base_settings = load_settings()
    args = _parse_args(
        default_requests=int(fault_cfg["requests_per_scenario"]),
        default_seed=int(raw_cfg["seed"]),
        default_window_s=float(base_settings.reliability.breaker.window_s),
    )
    main_settings = _with_breaker_window(base_settings, args.breaker_window_s)
    results_dir = _ROOT / str(fault_cfg["results_dir"])
    tmp_base = _ROOT / "results" / "tmp"

    report = run_fault_injection(
        base_settings=main_settings,
        fault_cfg=fault_cfg,
        requests=args.requests,
        seed=args.seed,
        results_dir=results_dir,
        tmp_base=tmp_base,
        out_name=args.out,
    )
    sensitivity_rows = run_window_sensitivity(
        base_settings=base_settings,
        fault_cfg=fault_cfg,
        requests=args.requests,
        seed=args.seed,
        results_dir=results_dir,
        tmp_base=tmp_base,
    )
    print_report(report, sensitivity_rows=sensitivity_rows)


if __name__ == "__main__":
    main()
