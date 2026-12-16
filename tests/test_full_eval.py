import json
from pathlib import Path

import httpx
import pytest

from eval.full_eval import (
    QUALITY_CAVEAT,
    evaluate_full_gateway,
    print_report,
    save_outputs,
    wilson_ci,
)
from eval.runner import load_jsonl, run_experiment


def _synthetic_fixture() -> tuple[list[dict], dict[str, tuple[str, list[dict]]]]:
    workload = [
        {
            "request_id": "r1",
            "kind": "faq",
            "prompt": "Where is my card?",
            "reference": "card_arrival",
            "intent": "card_arrival",
            "repeat_type": "fresh",
            "source_dataset": "PolyAI/banking77",
            "source_index": 1,
        },
        {
            "request_id": "r2",
            "kind": "faq",
            "prompt": "My card has not arrived yet.",
            "reference": "card_arrival",
            "intent": "card_arrival",
            "repeat_type": "paraphrase",
            "source_dataset": "PolyAI/banking77",
            "source_index": 2,
        },
        {
            "request_id": "r3",
            "kind": "faq",
            "prompt": "Cancel my card now.",
            "reference": "cancel_card",
            "intent": "cancel_card",
            "repeat_type": "fresh",
            "source_dataset": "PolyAI/banking77",
            "source_index": 3,
        },
        {
            "request_id": "r4",
            "kind": "medium",
            "prompt": "Summarize rain.",
            "reference": "Rain is water.",
            "intent": None,
            "repeat_type": None,
            "source_dataset": "databricks/databricks-dolly-15k",
            "source_index": 10,
        },
        {
            "request_id": "r5",
            "kind": "medium",
            "prompt": "Explain rainfall briefly.",
            "reference": "Water drops.",
            "intent": None,
            "repeat_type": None,
            "source_dataset": "databricks/databricks-dolly-15k",
            "source_index": 11,
        },
        {
            "request_id": "r6",
            "kind": "hard",
            "prompt": "What is 2 + 2?",
            "reference": "4",
            "intent": None,
            "repeat_type": None,
            "source_dataset": "openai/gsm8k",
            "source_index": 20,
        },
        {
            "request_id": "r7",
            "kind": "hard",
            "prompt": "What is 3 + 5?",
            "reference": "8",
            "intent": None,
            "repeat_type": None,
            "source_dataset": "openai/gsm8k",
            "source_index": 21,
        },
        {
            "request_id": "r8",
            "kind": "hard",
            "prompt": "Compute 2 plus 2.",
            "reference": "4",
            "intent": None,
            "repeat_type": None,
            "source_dataset": "openai/gsm8k",
            "source_index": 20,
        },
    ]

    def _row(
        req_id: str,
        kind: str,
        route: str,
        cache_status: str,
        cost: float,
        lat: float,
        content: str,
        p_tok: int = 20,
        c_tok: int = 10,
        status: str = "ok",
    ) -> dict:
        return {
            "request_id": req_id,
            "kind": kind,
            "route": route,
            "routed_to": "openai/gpt-oss-120b" if route == "hosted" else "llama3.2:3b",
            "cache_status": cache_status,
            "status": status,
            "finish_reason": "stop" if status == "ok" else "length",
            "content": content,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "cost_usd": cost,
            "latency_ms": lat,
        }

    hosted = [
        _row("r1", "faq", "hosted", "miss", 0.0010, 1000.0, "Card reply"),
        _row("r2", "faq", "hosted", "miss", 0.0010, 1000.0, "Card reply 2"),
        _row("r3", "faq", "hosted", "miss", 0.0010, 1000.0, "Cancel reply"),
        _row("r4", "medium", "hosted", "miss", 0.0020, 1500.0, "Rain summary"),
        _row("r5", "medium", "hosted", "miss", 0.0020, 1500.0, "Rain brief"),
        _row("r6", "hard", "hosted", "miss", 0.0010, 1200.0, "4"),
        _row("r7", "hard", "hosted", "miss", 0.0010, 1200.0, "8"),
        _row("r8", "hard", "hosted", "miss", 0.0010, 1200.0, "4"),
    ]
    local = [
        _row("r1", "faq", "local", "miss", 0.0, 5000.0, "Card local"),
        _row("r2", "faq", "local", "miss", 0.0, 5000.0, "Card local"),
        _row("r3", "faq", "local", "miss", 0.0, 5000.0, "Cancel local"),
        _row("r4", "medium", "local", "miss", 0.0, 7000.0, "Rain local"),
        _row("r5", "medium", "local", "miss", 0.0, 7000.0, "Rain local"),
        _row("r6", "hard", "local", "miss", 0.0, 6000.0, "4"),
        _row("r7", "hard", "local", "miss", 0.0, 6000.0, "99"),
        _row("r8", "hard", "local", "miss", 0.0, 6000.0, "4"),
    ]
    router_only = [
        _row("r1", "faq", "local", "miss", 0.0, 5000.0, "Card local"),
        _row("r2", "faq", "local", "miss", 0.0, 5000.0, "Card local"),
        _row("r3", "faq", "local", "miss", 0.0, 5000.0, "Cancel local"),
        _row("r4", "medium", "local", "miss", 0.0, 7000.0, "Rain local"),
        _row("r5", "medium", "local", "miss", 0.0, 7000.0, "Rain local"),
        _row("r6", "hard", "hosted", "miss", 0.0010, 1200.0, "4"),
        _row("r7", "hard", "hosted", "miss", 0.0010, 1200.0, "8"),
        _row("r8", "hard", "hosted", "miss", 0.0010, 1200.0, "4"),
    ]
    full = [
        # r1 stored miss (faq, card_arrival)
        _row("r1", "faq", "local", "miss", 0.0, 5000.0, "Answer r1", 21, 11),
        # r2 true semantic hit matching r1 (same intent card_arrival)
        _row("r2", "faq", "cache", "semantic_hit", 0.0, 20.0, "Answer r1", 21, 11),
        # r3 false semantic hit matching r1 (cancel_card != card_arrival)
        _row("r3", "faq", "cache", "semantic_hit", 0.0, 20.0, "Answer r1", 21, 11),
        # r4 stored miss (medium)
        _row("r4", "medium", "local", "miss", 0.0, 7000.0, "Answer r4", 22, 12),
        # r5 semantic hit on medium -> unlabeled because medium lacks intent/repeat_type
        _row("r5", "medium", "cache", "semantic_hit", 0.0, 20.0, "Answer r4", 22, 12),
        # r6 stored miss (hard, ref=4)
        _row("r6", "hard", "hosted", "miss", 0.0010, 1200.0, "4", 23, 13),
        # r7 miss (hard, ref=8), wrong answer
        _row("r7", "hard", "hosted", "miss", 0.0010, 1200.0, "9", 24, 14),
        # r8 exact hit on hard r6 (answer 4, correct)
        _row("r8", "hard", "cache", "exact_hit", 0.0, 15.0, "4", 23, 13),
    ]
    runs = {
        "always_hosted": ("baseline_a_strong", hosted),
        "always_local": ("baseline_b_local", local),
        "router_only": ("e2e_router", router_only),
        "router_plus_cache": ("e2e_full", full),
    }
    return workload, runs


def test_wilson_ci_known_counts() -> None:
    """Verify Wilson 95% score interval against hand-computed bounds."""
    r0, lo0, hi0 = wilson_ci(0, 0)
    assert (r0, lo0, hi0) == (0.0, 0.0, 0.0)

    rate_10, lo_10, hi_10 = wilson_ci(0, 10)
    assert rate_10 == 0.0
    assert lo_10 == 0.0
    assert hi_10 == pytest.approx(0.277533, abs=1e-4)

    rate_100, lo_100, hi_100 = wilson_ci(5, 100)
    assert rate_100 == pytest.approx(0.05)
    assert lo_100 == pytest.approx(0.02153, abs=1e-4)
    assert hi_100 == pytest.approx(0.11175, abs=1e-4)


def test_full_eval_determinism_ci_cost_avoided_and_false_hits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify paired bootstrap determinism, CI bounds, cost avoided, and false-hit rules."""
    workload, runs = _synthetic_fixture()

    rep_a = evaluate_full_gateway(
        workload_rows=workload,
        runs_by_config=runs,
        scored_details={},
        seed=42,
        resamples=500,
    )
    rep_b = evaluate_full_gateway(
        workload_rows=workload,
        runs_by_config=runs,
        scored_details={},
        seed=42,
        resamples=500,
    )
    assert rep_a == rep_b

    for cfg in rep_a["configs"]:
        for key in (
            "hard_accuracy",
            "cost_per_1k_usd",
            "hosted_share",
            "mean_latency_ms",
            "p50_latency_ms",
            "p95_latency_ms",
            "truncated_count",
            "error_count",
        ):
            m = cfg[key]
            assert m["ci_low"] <= m["value"] <= m["ci_high"]

    for diff in rep_a["paired_differences"].values():
        assert diff["ci_low"] <= diff["value"] <= diff["ci_high"]

    by_cfg = {c["config"]: c for c in rep_a["configs"]}
    assert by_cfg["always_local"]["cost_per_1k_usd"]["value"] == 0.0
    assert by_cfg["always_hosted"]["hard_accuracy"]["value"] == pytest.approx(1.0)
    assert by_cfg["router_plus_cache"]["hard_accuracy"]["value"] == pytest.approx(2 / 3, abs=1e-6)

    extra = rep_a["router_plus_cache_extra"]
    # router_only spent 0.0030 across 8 requests; router_plus_cache spent 0.0020 -> saved 0.0010 ($0.125/1k).
    assert extra["cost_avoided_vs_router_only"]["total_usd"]["value"] == pytest.approx(0.001)
    assert extra["cost_avoided_vs_router_only"]["per_1k_usd"]["value"] == pytest.approx(0.125)
    assert extra["cost_avoided_vs_router_only"]["per_1k_usd"]["ci_low"] <= 0.125

    fh = extra["semantic_false_hits"]
    # 3 semantic hits total: r2 (faq true), r3 (faq false), r5 (medium unlabeled).
    assert fh["semantic_hits"] == 3
    assert fh["labeled_semantic_hits"] == 2
    assert fh["unlabeled_semantic_hits"] == 1
    assert fh["false_hits"] == 1
    assert fh["false_hit_rate"] == pytest.approx(0.5)
    assert "medium.intent" in fh["missing_label_fields"]

    hm = extra["hard_accuracy_hits_vs_misses"]
    assert hm["cache_hits"]["requests"] == 1
    assert hm["cache_hits"]["accuracy"] == pytest.approx(1.0)
    assert hm["cache_misses"]["requests"] == 2
    assert hm["cache_misses"]["accuracy"] == pytest.approx(0.5)

    json_p, csv_p, png_p = save_outputs(rep_a, tmp_path / "full_eval", "unit_eval")
    assert json_p.exists() and csv_p.exists() and png_p.exists()

    print_report(rep_a)
    out = capsys.readouterr().out
    assert QUALITY_CAVEAT in out


def test_runner_fresh_cache_guard_and_warm_override(tmp_path: Path) -> None:
    """Verify runner refuses non-zero /stats unless --allow-warm-cache is enabled."""
    workload = tmp_path / "w.jsonl"
    workload.write_text(
        json.dumps({"request_id": "q1", "kind": "faq", "prompt": "Hello"}) + "\n",
        encoding="utf-8",
    )
    cfg = {
        "gateway_url": "http://127.0.0.1:8000",
        "results_dir": "results/runs",
        "progress_every": 10,
        "retry_limit": 1,
        "default_retry_wait_s": 1,
        "max_tokens_by_kind": {"faq": 300, "medium": 600, "hard": 1500},
        "model_limits": {"auto": {"rpm": 25, "tpm": 6500}},
    }

    def warm_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/stats":
            return httpx.Response(200, json={"total_requests": 5})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                "cost_usd": 0.0,
                "route": "cache",
                "routed_to": "llama3.2:3b",
                "route_reason": "cache",
                "cache_status": "semantic_hit",
                "similarity": 0.94,
            },
        )

    with pytest.raises(RuntimeError, match="not fresh"):
        run_experiment(
            workload_path=workload,
            model="auto",
            out_name="blocked_run",
            cfg=cfg,
            api_key="dev-key-change-me",
            results_dir=tmp_path / "runs",
            verify_fresh_cache=True,
            allow_warm_cache=False,
            transport=httpx.MockTransport(warm_handler),
        )

    summary = run_experiment(
        workload_path=workload,
        model="auto",
        out_name="warm_run",
        cfg=cfg,
        api_key="dev-key-change-me",
        results_dir=tmp_path / "runs",
        verify_fresh_cache=True,
        allow_warm_cache=True,
        transport=httpx.MockTransport(warm_handler),
    )
    assert summary["warm_cache"] is True
    rows = load_jsonl(tmp_path / "runs" / "warm_run.jsonl")
    assert rows[0]["similarity"] == pytest.approx(0.94)
