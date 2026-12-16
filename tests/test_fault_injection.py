import asyncio
import csv
import logging
import time
from pathlib import Path

import pytest

from eval.fault_injection import (
    _summarize_timeline,
    run_fault_injection,
    run_window_sensitivity,
    trace_scenario,
)
from gateway.config import (
    BreakerConfig,
    CacheConfig,
    ModelConfig,
    ReliabilityConfig,
    RetryConfig,
    Settings,
)


def _tiny_settings(tmp_path: Path, cooldown_s: float = 15.0) -> Settings:
    root = Path(__file__).resolve().parent.parent
    return Settings(
        root_dir=root,
        ollama_base_url="http://localhost:11434",
        groq_base_url="https://api.groq.com/openai/v1",
        groq_timeout_s=60.0,
        default_local_model="llama3.2:3b",
        request_timeout_s=10.0,
        db_path=tmp_path / "unused.db",
        pricing_path=root / "configs" / "pricing.yaml",
        api_keys=frozenset({"fault-test-key"}),
        models={
            "llama3.2:3b": ModelConfig(provider="ollama", route="local"),
            "openai/gpt-oss-120b": ModelConfig(provider="groq", route="hosted"),
        },
        cache=CacheConfig(enabled=False),
        reliability=ReliabilityConfig(
            fallback_on_rate_limit=True,
            retry=RetryConfig(
                max_attempts=2,
                base_delay_s=0.5,
                max_delay_s=4.0,
                jitter=True,
                max_retry_after_s=20.0,
            ),
            breaker=BreakerConfig(
                failure_threshold=2,
                window_s=30.0,
                cooldown_s=cooldown_s,
                half_open_max_calls=1,
            ),
            fallbacks={"openai/gpt-oss-120b": "llama3.2:3b"},
        ),
    )


def _fault_cfg() -> dict[str, float]:
    return {
        "hosted_latency_ms": 1800.0,
        "local_latency_ms": 7000.0,
        "fault_latency_ms": 50.0,
    }


def test_fault_injection_is_deterministic_across_all_metrics(tmp_path: Path) -> None:
    """Verify same seed yields identical rows for every metric including latencies."""
    settings = _tiny_settings(tmp_path)
    cfg = _fault_cfg()
    scenarios = (
        "healthy",
        "hard_outage",
        "flaky_30",
        "rate_limit_storm",
        "slow_provider",
        "outage_and_recovery",
    )

    rep_a = run_fault_injection(
        base_settings=settings,
        fault_cfg=cfg,
        requests=10,
        seed=42,
        results_dir=tmp_path / "out_a",
        tmp_base=tmp_path / "tmp_a",
        out_name="f_a",
        scenarios=scenarios,
    )
    rep_b = run_fault_injection(
        base_settings=settings,
        fault_cfg=cfg,
        requests=10,
        seed=42,
        results_dir=tmp_path / "out_b",
        tmp_base=tmp_path / "tmp_b",
        out_name="f_b",
        scenarios=scenarios,
    )

    assert "virtual" in rep_a["note"].lower()
    assert rep_a["rows"] == rep_b["rows"]
    assert (tmp_path / "out_a" / "f_a.json").exists()
    assert (tmp_path / "out_a" / "f_a.csv").exists()
    assert (tmp_path / "out_a" / "f_a.png").exists()
    assert not (tmp_path / "tmp_a").exists()


def test_fault_injection_different_seed_gives_different_latencies(
    tmp_path: Path,
) -> None:
    """Verify changing the seed changes simulated jittered latencies."""
    settings = _tiny_settings(tmp_path)
    cfg = _fault_cfg()

    rep_1 = run_fault_injection(
        base_settings=settings,
        fault_cfg=cfg,
        requests=8,
        seed=42,
        results_dir=tmp_path / "s1",
        tmp_base=tmp_path / "t1",
        out_name="s1",
        scenarios=("healthy",),
    )
    rep_2 = run_fault_injection(
        base_settings=settings,
        fault_cfg=cfg,
        requests=8,
        seed=99,
        results_dir=tmp_path / "s2",
        tmp_base=tmp_path / "t2",
        out_name="s2",
        scenarios=("healthy",),
    )

    assert rep_1["rows"][0]["p50_latency_ms"] != rep_2["rows"][0]["p50_latency_ms"]


def test_fault_injection_baseline_and_success_rates(tmp_path: Path) -> None:
    """Verify baseline disables retries/fallback and reliable mode preserves success."""
    settings = _tiny_settings(tmp_path)
    cfg = _fault_cfg()
    rep = run_fault_injection(
        base_settings=settings,
        fault_cfg=cfg,
        requests=6,
        seed=42,
        results_dir=tmp_path / "out",
        tmp_base=tmp_path / "tmp",
        out_name="base_check",
        scenarios=("healthy", "hard_outage", "rate_limit_storm", "slow_provider"),
    )
    by_key = {(r["scenario"], r["mode"]): r for r in rep["rows"]}

    for scenario in ("healthy", "hard_outage", "rate_limit_storm", "slow_provider"):
        base = by_key[(scenario, "baseline")]
        assert base["mean_attempts"] == 1.0
        assert base["fallback_rate"] == 0.0
        assert base["fail_fast_rejections"] == 0

    assert by_key[("healthy", "baseline")]["success_rate"] == 1.0
    assert by_key[("hard_outage", "baseline")]["success_rate"] == 0.0
    assert by_key[("hard_outage", "baseline")]["error_rate_502"] == 1.0
    assert by_key[("rate_limit_storm", "baseline")]["error_rate_429"] == 1.0
    assert by_key[("slow_provider", "baseline")]["p50_latency_ms"] == pytest.approx(60000.0)

    for scenario in ("healthy", "hard_outage", "rate_limit_storm", "slow_provider"):
        assert by_key[(scenario, "reliable")]["success_rate"] == 1.0

    # Local fallback latency (~7s) advances the virtual clock past cooldown_s=15s
    # after 2 rejected requests, letting one half-open probe run on request 5 (idx=4),
    # leaving 3 fail-fast rejections (idx=2, 3, 5) and 5 hosted calls (2+2+1).
    assert by_key[("hard_outage", "reliable")]["fail_fast_rejections"] == 3
    assert by_key[("hard_outage", "reliable")]["hosted_provider_calls"] == 5


def test_fault_injection_breaker_timeline_on_outage_and_recovery(
    tmp_path: Path,
) -> None:
    """Verify 1-based open/recovery metrics for reliable mode and None for baseline."""
    settings = _tiny_settings(tmp_path, cooldown_s=12.0)
    cfg = _fault_cfg()

    rep_a = run_fault_injection(
        base_settings=settings,
        fault_cfg=cfg,
        requests=15,
        seed=42,
        results_dir=tmp_path / "oar_a",
        tmp_base=tmp_path / "tmp_oa",
        out_name="oar_a",
        scenarios=("outage_and_recovery",),
    )
    rep_b = run_fault_injection(
        base_settings=settings,
        fault_cfg=cfg,
        requests=15,
        seed=42,
        results_dir=tmp_path / "oar_b",
        tmp_base=tmp_path / "tmp_ob",
        out_name="oar_b",
        scenarios=("outage_and_recovery",),
    )

    rel_a, base_a = rep_a["rows"]
    rel_b, _ = rep_b["rows"]
    assert rel_a == rel_b
    assert isinstance(rel_a["requests_to_open"], int) and rel_a["requests_to_open"] == 2
    assert isinstance(rel_a["requests_to_recover"], int) and rel_a["requests_to_recover"] >= 1
    assert isinstance(rel_a["seconds_to_recover"], float) and rel_a["seconds_to_recover"] > 0.0
    assert isinstance(rel_a["wasted_probes"], int) and rel_a["wasted_probes"] >= 0

    assert base_a["requests_to_open"] is None
    assert base_a["requests_to_recover"] is None
    assert base_a["seconds_to_recover"] is None
    assert base_a["wasted_probes"] == 0


def test_fault_injection_never_calls_real_sleep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify virtual-clock simulation never invokes time.sleep or asyncio.sleep."""
    def _forbid_sleep(*_args, **_kwargs):
        raise AssertionError("Real sleep should never be called")

    async def _forbid_async_sleep(*_args, **_kwargs):
        raise AssertionError("Real asyncio.sleep should never be called")

    monkeypatch.setattr(time, "sleep", _forbid_sleep)
    monkeypatch.setattr(asyncio, "sleep", _forbid_async_sleep)

    settings = _tiny_settings(tmp_path)
    run_fault_injection(
        base_settings=settings,
        fault_cfg=_fault_cfg(),
        requests=6,
        seed=42,
        results_dir=tmp_path / "no_sleep",
        tmp_base=tmp_path / "tmp_ns",
        out_name="no_sleep",
        scenarios=("healthy", "hard_outage", "rate_limit_storm", "slow_provider"),
    )


def test_fault_injection_timeline_consistent_with_report(tmp_path: Path) -> None:
    """Verify report fail_fast_rejections, hosted calls, and requests_to_open match timeline."""
    settings = _tiny_settings(tmp_path, cooldown_s=12.0)
    cfg = _fault_cfg()
    timeline = trace_scenario(
        scenario="outage_and_recovery",
        mode="reliable",
        requests=15,
        seed=42,
        base_settings=settings,
        fault_cfg=cfg,
        db_path=tmp_path / "tl.db",
    )
    summary = _summarize_timeline("outage_and_recovery", "reliable", 15, timeline)

    tl_hosted_calls = sum(
        1
        for entry in timeline
        for ev in entry["events"]
        if ev["kind"] in ("hosted_call", "half_open_probe")
    )
    tl_rejections = sum(
        1
        for entry in timeline
        for ev in entry["events"]
        if ev["kind"] == "fail_fast_rejection"
    )
    tl_wasted = sum(
        1
        for entry in timeline
        if 5 <= entry["request_index"] < 10
        and any(ev["kind"] == "half_open_probe" for ev in entry["events"])
        and any(ev["kind"] == "hosted_failure" for ev in entry["events"])
    )
    assert len(timeline) == 15
    assert summary["hosted_provider_calls"] == tl_hosted_calls
    assert summary["fail_fast_rejections"] == tl_rejections
    assert summary["requests_to_open"] == 2
    assert summary["wasted_probes"] == tl_wasted
    assert summary["requests_to_recover"] >= 1
    assert summary["seconds_to_recover"] > 0.0


def test_fault_injection_recovery_metrics_1based_and_baseline_none() -> None:
    """Verify 1-based requests_to_recover, seconds_to_recover, wasted_probes, and None."""
    # requests=6 -> outage_start=2, recovery_start=4
    reliable_tl = [
        {"request_index": 0, "start_s": 0.0, "end_s": 1.0, "breaker_before": "closed", "events": [{"kind": "hosted_call"}], "status_code": 200, "route": "hosted", "attempts": 1, "breaker_after": "closed"},
        {"request_index": 1, "start_s": 1.0, "end_s": 2.0, "breaker_before": "closed", "events": [{"kind": "hosted_call"}], "status_code": 200, "route": "hosted", "attempts": 1, "breaker_after": "closed"},
        {"request_index": 2, "start_s": 2.0, "end_s": 9.0, "breaker_before": "closed", "events": [{"kind": "hosted_call"}, {"kind": "hosted_failure"}], "status_code": 200, "route": "fallback", "attempts": 2, "breaker_after": "open"},
        {"request_index": 3, "start_s": 9.0, "end_s": 16.0, "breaker_before": "half_open", "events": [{"kind": "half_open_probe"}, {"kind": "hosted_failure"}], "status_code": 200, "route": "fallback", "attempts": 2, "breaker_after": "open"},
        {"request_index": 4, "start_s": 16.0, "end_s": 23.0, "breaker_before": "open", "events": [{"kind": "fail_fast_rejection"}], "status_code": 200, "route": "fallback", "attempts": 1, "breaker_after": "half_open"},
        {"request_index": 5, "start_s": 23.0, "end_s": 25.0, "breaker_before": "half_open", "events": [{"kind": "half_open_probe"}], "status_code": 200, "route": "hosted", "attempts": 1, "breaker_after": "closed"},
    ]
    rel = _summarize_timeline("outage_and_recovery", "reliable", 6, reliable_tl)
    assert rel["requests_to_open"] == 1
    assert rel["requests_to_recover"] == 2
    assert rel["seconds_to_recover"] == 9.0
    assert rel["wasted_probes"] == 1

    baseline_tl = [
        {"request_index": i, "start_s": float(i), "end_s": float(i + 1), "breaker_before": "closed", "events": [{"kind": "hosted_call"}], "status_code": 502 if 2 <= i < 4 else 200, "route": "hosted", "attempts": 1, "breaker_after": "closed"}
        for i in range(6)
    ]
    base = _summarize_timeline("outage_and_recovery", "baseline", 6, baseline_tl)
    assert base["requests_to_open"] is None
    assert base["requests_to_recover"] is None
    assert base["seconds_to_recover"] is None
    assert base["wasted_probes"] == 0


def test_fault_injection_window_sensitivity_and_logger_restore(tmp_path: Path) -> None:
    """Verify sensitivity.csv schema and that logger levels are restored after running."""
    gw_logger = logging.getLogger("gateway")
    hx_logger = logging.getLogger("httpx")
    gw_logger.setLevel(logging.INFO)
    hx_logger.setLevel(logging.WARNING)

    settings = _tiny_settings(tmp_path, cooldown_s=12.0)
    rows = run_window_sensitivity(
        base_settings=settings,
        fault_cfg=_fault_cfg(),
        requests=15,
        seed=42,
        results_dir=tmp_path / "sens_out",
        tmp_base=tmp_path / "tmp_sens",
        windows_s=(30.0, 120.0),
    )

    assert gw_logger.level == logging.INFO
    assert hx_logger.level == logging.WARNING
    assert len(rows) == 2
    assert [r["window_s"] for r in rows] == [30.0, 120.0]
    csv_path = tmp_path / "sens_out" / "sensitivity.csv"
    assert csv_path.exists()
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == [
            "window_s",
            "requests_to_open",
            "hosted_provider_calls",
            "fail_fast_rejections",
            "wasted_probes",
            "seconds_to_recover",
            "p95_latency_ms",
        ]
        assert len(list(reader)) == 2

