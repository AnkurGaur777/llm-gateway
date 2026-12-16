import json
import math
from pathlib import Path

import pytest

from eval.cache_experiment import resolve_token_averages, run_cache_experiment
from gateway.pricing import ModelPrice
from tests.test_cache_semantic import FakeEmbedder


def _test_cfg(tmp_path: Path) -> dict:
    return {
        "sweep": {"embedding_model": "all-MiniLM-L6-v2"},
        "cache": {
            "exact_db_path": str(tmp_path / "real_exact.db"),
            "semantic_db_path": str(tmp_path / "real_semantic.db"),
            "ttl_s": 86400,
            "max_entries": 1000,
            "semantic_threshold": 0.78,
        },
        "cache_experiment": {
            "mixes": ["default"],
            "workloads_dir": "data/workloads",
            "results_dir": str(tmp_path / "results"),
            "tmp_dir": str(tmp_path / "results_tmp"),
            "runs_dir": str(tmp_path / "runs"),
            "primary_baseline": "baseline_a_strong",
            "fallback_baseline": "baseline_b_local",
            "priced_model": "openai/gpt-oss-120b",
            "semantic_thresholds": [0.70, 0.78, 0.85],
            "false_hit_examples_limit": 10,
        },
    }


def _fake_workload() -> list[dict]:
    return [
        {
            "request_id": "r1",
            "kind": "faq",
            "prompt": "Where is my card?",
            "reference": "card_arrival",
            "intent": "card_arrival",
        },
        {
            "request_id": "r2",
            "kind": "faq",
            "prompt": "Where is my card?",
            "reference": "card_arrival",
            "intent": "card_arrival",
        },
        {
            "request_id": "r3",
            "kind": "faq",
            "prompt": "Has my card shipped yet?",
            "reference": "card_arrival",
            "intent": "card_arrival",
        },
        {
            "request_id": "r4",
            "kind": "faq",
            "prompt": "Cancel my card order",
            "reference": "lost_or_stolen_card",
            "intent": "lost_or_stolen_card",
        },
        {
            "request_id": "r5",
            "kind": "medium",
            "prompt": "Explain photosynthesis simply",
            "reference": "Plants convert light.",
            "intent": None,
        },
        {
            "request_id": "r6",
            "kind": "medium",
            "prompt": "Explain photosynthesis briefly",
            "reference": "Plants use sunlight.",
            "intent": None,
        },
        {
            "request_id": "r7",
            "kind": "hard",
            "prompt": "Solve x + 5 = 10",
            "reference": "5",
            "intent": None,
        },
        {
            "request_id": "r8",
            "kind": "hard",
            "prompt": "Find x if x + 5 = 10",
            "reference": "99",
            "intent": None,
        },
    ]


def test_cache_experiment_hits_false_hits_and_isolation(tmp_path: Path) -> None:
    """Verify hit counts, false-hit detection, medium unlabeled status, and DB isolation."""
    cfg = _test_cfg(tmp_path)
    embedder = FakeEmbedder(
        {
            "Where is my card?": [1.0, 0.0, 0.0],
            "Has my card shipped yet?": [0.90, math.sqrt(1.0 - 0.90**2), 0.0],
            "Cancel my card order": [0.80, math.sqrt(1.0 - 0.80**2), 0.0],
            "Explain photosynthesis simply": [0.0, 1.0, 0.0],
            "Explain photosynthesis briefly": [0.0, 0.92, math.sqrt(1.0 - 0.92**2)],
            "Solve x + 5 = 10": [0.0, 0.0, 1.0],
            "Find x if x + 5 = 10": [0.0, 0.0, 1.0],
        }
    )
    pricing = {
        "openai/gpt-oss-120b": ModelPrice(input_per_1m=0.15, output_per_1m=0.60)
    }
    token_avgs = {
        "faq": (100.0, 50.0),
        "medium": (200.0, 300.0),
        "hard": (150.0, 400.0),
    }

    results_dir = tmp_path / "results"
    tmp_base = tmp_path / "results_tmp"
    report = run_cache_experiment(
        workloads_by_mix={"default": _fake_workload()},
        cfg=cfg,
        pricing=pricing,
        token_averages=token_avgs,
        token_source="baseline_a_strong",
        results_dir=results_dir,
        tmp_base=tmp_base,
        out_name="test_exp",
        embedder=embedder,
    )

    by_cfg = {row["config"]: row for row in report["rows"]}

    assert by_cfg["no_cache"]["exact_hits"] == 0
    assert by_cfg["no_cache"]["semantic_hits"] == 0
    assert by_cfg["no_cache"]["misses"] == 8

    assert by_cfg["exact_only"]["exact_hits"] == 1
    assert by_cfg["exact_only"]["semantic_hits"] == 0
    assert by_cfg["exact_only"]["misses"] == 7

    sem_78 = by_cfg["exact_plus_semantic_0.78"]
    assert sem_78["exact_hits"] == 1
    assert sem_78["semantic_hits"] == 4
    assert sem_78["misses"] == 3
    assert sem_78["hit_rate"] == pytest.approx(5 / 8)
    assert sem_78["medium_false_hit_rate"] == "unlabeled"
    assert sem_78["faq_false_hit_rate"] == pytest.approx(0.5)
    assert sem_78["hard_false_hit_rate"] == pytest.approx(1.0)
    assert sem_78["false_hits"] == 2
    assert sem_78["false_hit_rate"] == pytest.approx(2 / 3)
    assert sem_78["estimated_cost_avoided_usd"] > 0.0
    assert sem_78["cost_per_1k_with_cache_usd"] < sem_78["cost_per_1k_without_cache_usd"]

    sem_85 = by_cfg["exact_plus_semantic_0.85"]
    assert sem_85["faq_false_hit_rate"] == 0.0

    details_lines = (
        (results_dir / "test_exp.details.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert details_lines
    first_example = json.loads(details_lines[0])
    assert {"current_prompt", "matched_prompt", "similarity"} <= set(
        first_example.keys()
    )

    assert (results_dir / "test_exp.json").exists()
    assert (results_dir / "test_exp.csv").exists()
    assert (results_dir / "test_exp.png").exists()
    assert not Path(cfg["cache"]["exact_db_path"]).exists()
    assert not Path(cfg["cache"]["semantic_db_path"]).exists()
    assert not tmp_base.exists()


def test_resolve_token_averages_falls_back_to_local_and_filters_ok(
    tmp_path: Path,
) -> None:
    """Verify baseline fallback to baseline_b_local and ok-only token averaging."""
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    local_file = runs_dir / "baseline_b_local.jsonl"
    local_file.write_text(
        "\n".join(
            [
                json.dumps({"kind": "faq", "status": "ok", "prompt_tokens": 100, "completion_tokens": 20}),
                json.dumps({"kind": "faq", "status": "error", "prompt_tokens": 0, "completion_tokens": 0}),
                json.dumps({"kind": "medium", "status": "ok", "prompt_tokens": 200, "completion_tokens": 80}),
                json.dumps({"kind": "hard", "status": "ok", "prompt_tokens": 300, "completion_tokens": 120}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    avgs, source, notice = resolve_token_averages(
        runs_dir=runs_dir,
        primary_name="baseline_a_strong",
        fallback_name="baseline_b_local",
    )
    assert source == "baseline_b_local"
    assert notice is not None and "baseline_b_local" in notice
    assert avgs["faq"] == (100.0, 20.0)
    assert avgs["medium"] == (200.0, 80.0)
    assert avgs["hard"] == (300.0, 120.0)
