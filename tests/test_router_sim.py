import json
from pathlib import Path

import pytest

from eval.router_sim import ORACLE_POLICY_NAME, run_router_simulation, save_outputs
from tests.test_cache_semantic import FakeEmbedder


def _sim_cfg() -> dict:
    return {
        "seed": 42,
        "sweep": {"embedding_model": "all-MiniLM-L6-v2"},
        "score": {"numeric_tolerance": 1e-6},
        "router": {
            "min_numbers": 2,
            "max_prompt_chars": 200,
            "keywords": ["total", "how many"],
            "cv_folds": 5,
        },
    }


def _build_fixture_rows() -> tuple[list[dict], list[dict], list[dict], dict[str, list[float]]]:
    # 10 ok rows (5 faq, 5 hard) + 1 excluded truncated row so 5-fold CV works cleanly.
    workload: list[dict] = []
    local_rows: list[dict] = []
    hosted_rows: list[dict] = []
    vectors: dict[str, list[float]] = {}

    for i in range(5):
        req_id = f"faq-{i}"
        prompt = f"Check card status {i}"
        vectors[prompt] = [1.0, 0.0]
        workload.append(
            {"request_id": req_id, "kind": "faq", "prompt": prompt, "reference": "card"}
        )
        local_rows.append(
            {"request_id": req_id, "status": "ok", "content": "ok", "cost_usd": 0.0}
        )
        hosted_rows.append(
            {"request_id": req_id, "status": "ok", "content": "ok", "cost_usd": 0.002}
        )

    # First 3 hard: local wrong, hosted right; last 2 hard: both right.
    for i in range(5):
        req_id = f"hard-{i}"
        prompt = f"Total of {i} and {i + 1}?"
        vectors[prompt] = [0.0, 1.0]
        ref = str(2 * i + 1)
        local_ans = "999" if i < 3 else ref
        workload.append(
            {"request_id": req_id, "kind": "hard", "prompt": prompt, "reference": ref}
        )
        local_rows.append(
            {"request_id": req_id, "status": "ok", "content": local_ans, "cost_usd": 0.0}
        )
        hosted_rows.append(
            {"request_id": req_id, "status": "ok", "content": ref, "cost_usd": 0.004}
        )

    workload.append(
        {"request_id": "excluded-1", "kind": "medium", "prompt": "Explain", "reference": "x"}
    )
    local_rows.append(
        {"request_id": "excluded-1", "status": "truncated", "content": "", "cost_usd": 0.0}
    )
    hosted_rows.append(
        {"request_id": "excluded-1", "status": "ok", "content": "done", "cost_usd": 0.003}
    )

    return workload, local_rows, hosted_rows, vectors


def test_router_sim_policy_cost_and_accuracy(tmp_path: Path) -> None:
    """Verify joined exclusions, policy costs per 1k, hard accuracy, and outputs."""
    workload, local_rows, hosted_rows, vectors = _build_fixture_rows()
    report = run_router_simulation(
        workload_rows=workload,
        local_rows=local_rows,
        hosted_rows=hosted_rows,
        cfg=_sim_cfg(),
        workload_label="fixture.jsonl",
        embedder=FakeEmbedder(vectors),
    )

    assert report["total_workload_requests"] == 11
    assert report["joined_ok_requests"] == 10
    assert report["excluded_requests"] == 1
    assert "proxy for difficulty" in report["target_note"]

    by_policy = {p["policy"]: p for p in report["policies"]}

    local_p = by_policy["always_local"]
    assert local_p["hosted_share"] == 0.0
    assert local_p["hard_accuracy"] == pytest.approx(0.4)
    assert local_p["cost_per_1k_requests_usd"] == 0.0
    assert local_p["wasted_hosted_total"] == 0

    hosted_p = by_policy["always_hosted"]
    assert hosted_p["hosted_share"] == 1.0
    assert hosted_p["hard_accuracy"] == pytest.approx(1.0)
    assert hosted_p["cost_per_1k_requests_usd"] == pytest.approx(
        ((5 * 0.002 + 5 * 0.004) / 10) * 1000.0
    )
    assert hosted_p["wasted_faq_hosted"] == 5

    rule_p = by_policy["rule_router"]
    assert rule_p["hosted_share"] == pytest.approx(0.5)
    assert rule_p["hard_accuracy"] == pytest.approx(1.0)
    assert rule_p["cost_per_1k_requests_usd"] == pytest.approx(
        ((5 * 0.004) / 10) * 1000.0
    )
    assert rule_p["target_precision"] == 1.0
    assert rule_p["target_recall"] == 1.0

    emb_p = by_policy["embedding_router"]
    assert emb_p["hard_accuracy"] == pytest.approx(1.0)
    assert emb_p["target_precision"] == 1.0
    assert emb_p["target_recall"] == 1.0

    oracle_p = by_policy[ORACLE_POLICY_NAME]
    assert oracle_p["hard_hosted_share"] == pytest.approx(0.6)
    assert oracle_p["hard_accuracy"] == pytest.approx(1.0)
    assert oracle_p["cost_per_1k_requests_usd"] == pytest.approx(
        ((3 * 0.004) / 10) * 1000.0
    )

    json_path, csv_path, plot_path = save_outputs(report, tmp_path, "sim_test")
    assert json.loads(json_path.read_text(encoding="utf-8"))["joined_ok_requests"] == 10
    assert csv_path.exists()
    assert plot_path.exists()
