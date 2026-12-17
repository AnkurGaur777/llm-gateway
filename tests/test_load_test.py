import csv
import json
from pathlib import Path

import pytest

from eval.load_test import (
    AUTO_ROUTER_NOTE,
    RELATIVE_NOTE,
    _CSV_FIELDS,
    build_load_payloads,
    build_temp_config,
    compute_latency_stats,
    compute_overhead,
    generate_faq_prompts,
    generate_unique_prompts,
    parse_args,
    parse_float_list,
    parse_int_list,
    print_report,
    save_outputs,
)


def test_latency_stats_and_overhead_arithmetic() -> None:
    """Verify percentile and gateway-minus-baseline overhead math on synthetic inputs."""
    gw = compute_latency_stats([10.0, 20.0, 30.0, 40.0, 50.0])
    base = compute_latency_stats([2.0, 4.0, 6.0, 8.0, 10.0])

    assert gw["mean_ms"] == 30.0
    assert gw["p50_ms"] == 30.0
    assert gw["p95_ms"] == pytest.approx(48.0)
    assert gw["p99_ms"] == pytest.approx(49.6)

    assert base["p50_ms"] == 6.0
    assert base["p95_ms"] == pytest.approx(9.6)

    overhead = compute_overhead(gw, base)
    assert overhead["overhead_p50_ms"] == pytest.approx(24.0)
    assert overhead["overhead_p95_ms"] == pytest.approx(38.4)


def test_unique_prompt_generators_never_repeat() -> None:
    """Verify hosted_miss and auto_router prompt generators produce all unique prompts."""
    prompts = generate_unique_prompts(count=2200, seed=42)
    assert len(prompts) == 2200
    assert len(set(prompts)) == 2200

    faq_prompts = generate_faq_prompts(count=2200, seed=42)
    assert len(faq_prompts) == 2200
    assert len(set(faq_prompts)) == 2200


def test_exact_hit_repeats_identical_payload() -> None:
    """Verify exact_hit scenario emits identical JSON request bodies."""
    payloads = build_load_payloads("exact_hit", count=25, seed=42)
    assert len(payloads) == 25
    first = json.dumps(payloads[0], sort_keys=True)
    assert all(json.dumps(p, sort_keys=True) == first for p in payloads)


def test_cli_argument_parsing_and_temp_config(tmp_path: Path) -> None:
    """Verify CLI flag parsing and temporary config overrides without touching settings.yaml."""
    args = parse_args(
        [
            "--concurrency",
            "1,10,50,100",
            "--requests",
            "2000",
            "--stub-delay-ms",
            "0,50",
            "--out",
            "load_run",
            "--seed",
            "42",
        ]
    )
    assert parse_int_list(args.concurrency) == [1, 10, 50, 100]
    assert parse_float_list(args.stub_delay_ms) == [0.0, 50.0]
    assert args.requests == 2000
    assert args.out == "load_run"
    assert args.seed == 42

    base_settings = Path(__file__).resolve().parent.parent / "configs" / "settings.yaml"
    cfg_miss = build_temp_config(
        base_settings, tmp_path, "http://127.0.0.1:9001", "http://127.0.0.1:9002", "hosted_miss"
    )
    assert cfg_miss["gateway"]["groq_base_url"] == "http://127.0.0.1:9001/openai/v1"
    assert cfg_miss["gateway"]["ollama_base_url"] == "http://127.0.0.1:9002"
    assert cfg_miss["keys"]["default"]["rpm"] == 1_000_000
    assert cfg_miss["keys"]["default"]["daily_budget_usd"] == 1000.0
    assert cfg_miss["cache"]["enabled"] is True

    cfg_router = build_temp_config(
        base_settings, tmp_path, "http://127.0.0.1:9001", "http://127.0.0.1:9002", "auto_router"
    )
    assert cfg_router["router"]["active"] == "embedding"
    assert cfg_router["cache"]["enabled"] is False


def test_load_results_schema_outputs_and_note(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify CSV/JSON/PNG outputs, schema fields, and relative-overhead print note."""
    report = {
        "out_name": "schema_check",
        "seed": 42,
        "requests": 100,
        "warmup": 10,
        "concurrency_levels": [1, 10],
        "stub_delay_ms_levels": [0.0],
        "scenarios": ["hosted_miss"],
        "note": RELATIVE_NOTE,
        "auto_router_note": AUTO_ROUTER_NOTE,
        "environment": {
            "python_version": "3.13.3",
            "os": "Windows",
            "cpu_count": 8,
            "uvicorn_workers": 1,
            "psutil_available": False,
        },
        "config": {"hosted_miss": {"keys": {"default": {"rpm": 1_000_000}}}},
        "baselines": [],
        "rows": [
            {
                "scenario": "hosted_miss",
                "concurrency": 1,
                "stub_delay_ms": 0.0,
                "requests": 100,
                "throughput_rps": 120.5,
                "p50_ms": 8.0,
                "p95_ms": 15.0,
                "p99_ms": 20.0,
                "mean_ms": 8.5,
                "baseline_p50_ms": 1.0,
                "baseline_p95_ms": 2.0,
                "baseline_throughput_rps": 500.0,
                "overhead_p50_ms": 7.0,
                "overhead_p95_ms": 13.0,
                "error_count": 0,
                "error_rate": 0.0,
                "local_share": 0.0,
                "peak_rss_mb": None,
                "mean_cpu_pct": None,
            }
        ],
    }

    json_p, csv_p, png_p = save_outputs(report, tmp_path / "load", "schema_check")
    assert json_p.exists() and csv_p.exists() and png_p.exists()

    loaded = json.loads(json_p.read_text(encoding="utf-8"))
    assert loaded["environment"]["uvicorn_workers"] == 1
    assert loaded["note"] == RELATIVE_NOTE

    with csv_p.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == _CSV_FIELDS
        assert len(list(reader)) == 1

    print_report(report)
    out = capsys.readouterr().out
    assert RELATIVE_NOTE in out
