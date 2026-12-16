from pathlib import Path

import pytest

from eval.cascade_sim import (
    ORACLE_POLICY_NAME,
    bootstrap_ci,
    decide_consistency,
    decide_unanimous,
    run_cascade_simulation,
    save_outputs,
)
import numpy as np


def test_consistency_and_unanimous_decisions() -> None:
    """Verify 2-of-3 majority agreement and unanimous agreement logic."""
    agree_two = [{"content": "Answer: 10"}, {"content": "10.0"}, {"content": "99"}]
    assert decide_consistency(agree_two) == (True, 10.0)
    assert decide_unanimous(agree_two) == (False, None)

    agree_with_none = [{"content": "10"}, {"content": "no number"}, {"content": "10"}]
    assert decide_consistency(agree_with_none) == (True, 10.0)
    assert decide_unanimous(agree_with_none) == (False, None)

    all_disagree = [{"content": "1"}, {"content": "2"}, {"content": "3"}]
    assert decide_consistency(all_disagree) == (False, None)

    all_agree = [{"content": "42"}, {"content": "Answer: 42"}, {"content": "$42"}]
    assert decide_unanimous(all_agree) == (True, 42.0)


def test_cascade_simulation_metrics_cost_and_bootstrap(tmp_path: Path) -> None:
    """Verify escalation rates, false accepts, costs, latencies, and bootstrap CI."""
    workload = [
        {"request_id": "h1", "kind": "hard", "reference": "10"},
        {"request_id": "h2", "kind": "hard", "reference": "20"},
        {"request_id": "h3", "kind": "hard", "reference": "30"},
        {"request_id": "faq1", "kind": "faq", "reference": "card"},
    ]
    # h1: local=10 (ok), samples=[10, 99] -> majority accepts 10 (correct), unanimous escalates
    # h2: local=99 (wrong), samples=[99, 10] -> majority wrongly accepts 99 (false_accept!)
    # h3: local=no number, samples=[30, 5] -> format escalates, consistency escalates
    local_rows = [
        {"request_id": "h1", "status": "ok", "content": "10", "cost_usd": 0.0, "latency_ms": 100.0},
        {"request_id": "h2", "status": "ok", "content": "99", "cost_usd": 0.0, "latency_ms": 100.0},
        {"request_id": "h3", "status": "ok", "content": "unclear", "cost_usd": 0.0, "latency_ms": 100.0},
    ]
    sample_rows = [
        {"request_id": "h1", "sample_index": 0, "status": "ok", "content": "10", "latency_ms": 110.0},
        {"request_id": "h1", "sample_index": 1, "status": "ok", "content": "99", "latency_ms": 120.0},
        {"request_id": "h2", "sample_index": 0, "status": "ok", "content": "99", "latency_ms": 110.0},
        {"request_id": "h2", "sample_index": 1, "status": "ok", "content": "10", "latency_ms": 120.0},
        {"request_id": "h3", "sample_index": 0, "status": "ok", "content": "30", "latency_ms": 110.0},
        {"request_id": "h3", "sample_index": 1, "status": "ok", "content": "5", "latency_ms": 120.0},
    ]
    hosted_rows = [
        {"request_id": "h1", "status": "ok", "content": "10", "cost_usd": 0.003, "latency_ms": 50.0},
        {"request_id": "h2", "status": "ok", "content": "20", "cost_usd": 0.003, "latency_ms": 50.0},
        {"request_id": "h3", "status": "ok", "content": "30", "cost_usd": 0.003, "latency_ms": 50.0},
    ]

    report_a = run_cascade_simulation(
        workload, sample_rows, local_rows, hosted_rows, seed=42, n_resamples=1000
    )
    report_b = run_cascade_simulation(
        workload, sample_rows, local_rows, hosted_rows, seed=42, n_resamples=1000
    )
    assert report_a == report_b
    assert report_a["joined_hard_requests"] == 3
    assert report_a["samples_per_request_total"] == 3

    by_pol = {p["policy"]: p for p in report_a["policies"]}

    fmt = by_pol["cascade_format"]
    assert fmt["escalation_rate"] == pytest.approx(1 / 3)
    assert fmt["accepted_count"] == 2
    assert fmt["accepted_accuracy"] == pytest.approx(0.5)
    assert fmt["false_accepts"] == 1
    assert fmt["cost_per_1k_requests_usd"] == pytest.approx((0.003 / 3) * 1000.0)

    cons = by_pol["cascade_consistency"]
    assert cons["escalation_rate"] == pytest.approx(1 / 3)
    assert cons["accepted_count"] == 2
    assert cons["false_accepts"] == 1
    assert cons["accuracy"] == pytest.approx(2 / 3)
    # h1, h2: 100+110+120=330ms; h3: 330+50=380ms -> mean = (330+330+380)/3
    assert cons["mean_latency_ms"] == pytest.approx((330.0 + 330.0 + 380.0) / 3.0, abs=0.1)

    unan = by_pol["cascade_unanimous"]
    assert unan["escalation_rate"] == pytest.approx(1.0)
    assert unan["accepted_count"] == 0
    assert unan["accepted_accuracy"] is None
    assert unan["accuracy"] == pytest.approx(1.0)
    assert unan["cost_per_1k_requests_usd"] == pytest.approx(3.0)

    oracle = by_pol[ORACLE_POLICY_NAME]
    assert oracle["escalation_rate"] == pytest.approx(2 / 3)
    assert oracle["false_accepts"] == 0
    assert oracle["accuracy"] == pytest.approx(1.0)

    for row in report_a["policies"]:
        assert row["accuracy_ci_low"] <= row["accuracy"] <= row["accuracy_ci_high"]

    json_path, csv_path, plot_path = save_outputs(report_a, tmp_path, "cascade_test")
    assert json_path.exists()
    assert csv_path.exists()
    assert plot_path.exists()


def test_bootstrap_ci_reproducible() -> None:
    """Verify paired bootstrap CI returns deterministic bounds for a fixed seed."""
    rng = np.random.default_rng(42)
    indices = rng.integers(0, 4, size=(1000, 4))
    ci = bootstrap_ci([True, False, True, True], [True, True, True, True], indices)
    assert ci["diff_vs_hosted"] == pytest.approx(-0.25)
    assert ci["diff_vs_hosted_ci_low"] <= ci["diff_vs_hosted"] <= ci["diff_vs_hosted_ci_high"]
