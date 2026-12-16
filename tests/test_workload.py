import pytest

from eval.workload import (
    SourceItem,
    extract_gsm8k_answer,
    generate_workload,
)


def _fake_config(total_requests: int = 100) -> dict:
    return {
        "seed": 42,
        "total_requests": total_requests,
        "mixes": {
            "default": {"faq": 0.60, "medium": 0.25, "hard": 0.15},
        },
        "faq": {
            "zipf_exponent": 1.1,
            "exact_repeat_fraction": 0.25,
            "paraphrase_fraction": 0.35,
        },
    }


def _fake_pools() -> tuple[dict[str, list[SourceItem]], list[SourceItem], list[SourceItem]]:
    faq_pool = {
        f"intent_{i}": [
            SourceItem(
                prompt=f"Intent {i} query variation {j}",
                reference=f"intent_{i}",
                source_dataset="PolyAI/banking77",
                source_index=i * 10 + j,
                intent=f"intent_{i}",
            )
            for j in range(10)
        ]
        for i in range(4)
    }
    medium_pool = [
        SourceItem(
            prompt=f"Write a short summary about topic {i}",
            reference=f"Summary text {i}",
            source_dataset="databricks/databricks-dolly-15k",
            source_index=i,
        )
        for i in range(40)
    ]
    hard_pool = [
        SourceItem(
            prompt=f"If Alice has {i} apples and buys 2 more, how many?",
            reference=extract_gsm8k_answer(f"She gets {i} + 2.\n#### {i + 2}"),
            source_dataset="openai/gsm8k",
            source_index=i,
        )
        for i in range(30)
    ]
    return faq_pool, medium_pool, hard_pool


def test_generate_workload_is_deterministic() -> None:
    """Verify identical seed produces identical workload records and summary."""
    cfg = _fake_config()
    faq_pool, medium_pool, hard_pool = _fake_pools()

    records_a, summary_a = generate_workload("default", cfg, faq_pool, medium_pool, hard_pool)
    records_b, summary_b = generate_workload("default", cfg, faq_pool, medium_pool, hard_pool)

    assert records_a == records_b
    assert summary_a == summary_b


def test_generate_workload_matches_mix_fractions() -> None:
    """Verify generated kind fractions match the configured mix within tolerance."""
    cfg = _fake_config(total_requests=200)
    faq_pool, medium_pool, hard_pool = _fake_pools()
    records, summary = generate_workload("default", cfg, faq_pool, medium_pool, hard_pool)

    total = len(records)
    assert total == 200
    counts = summary["counts_by_kind"]
    assert counts["faq"] / total == pytest.approx(0.60, abs=0.02)
    assert counts["medium"] / total == pytest.approx(0.25, abs=0.02)
    assert counts["hard"] / total == pytest.approx(0.15, abs=0.02)


def test_hard_requests_have_numeric_references() -> None:
    """Verify every hard request carries a parseable numeric reference."""
    cfg = _fake_config(total_requests=100)
    faq_pool, medium_pool, hard_pool = _fake_pools()
    records, _ = generate_workload("default", cfg, faq_pool, medium_pool, hard_pool)

    hard_rows = [row for row in records if row["kind"] == "hard"]
    assert hard_rows
    for row in hard_rows:
        float(row["reference"])


def test_exact_repeats_match_earlier_prompts() -> None:
    """Verify every exact repeat is identical to an earlier prompt in the workload."""
    cfg = _fake_config(total_requests=120)
    faq_pool, medium_pool, hard_pool = _fake_pools()
    records, _ = generate_workload("default", cfg, faq_pool, medium_pool, hard_pool)

    seen_prompts: set[str] = set()
    exact_count = 0
    for row in records:
        if row["repeat_type"] == "exact":
            exact_count += 1
            assert row["prompt"] in seen_prompts
        seen_prompts.add(row["prompt"])

    assert exact_count > 0


def test_extract_gsm8k_answer_handles_commas_and_decimals() -> None:
    """Verify GSM8K #### numeric extraction strips formatting."""
    assert extract_gsm8k_answer("Step 1\n#### 1,234") == "1234"
    assert extract_gsm8k_answer("Step 1\n#### -42.5") == "-42.5"
    with pytest.raises(ValueError):
        extract_gsm8k_answer("No marker here")
