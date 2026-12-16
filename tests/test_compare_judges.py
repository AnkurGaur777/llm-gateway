import pytest

from eval.compare_judges import compare_judge_reports


def test_compare_judges_paired_diff_and_improved_worse_counts() -> None:
    """Verify paired retention difference, CI, and improved/worse/same counts."""
    report_a = {
        "pairs": [
            {"request_id": "r1", "kind": "faq", "combined_verdict": "reference_win"},
            {"request_id": "r2", "kind": "faq", "combined_verdict": "tie"},
            {"request_id": "r3", "kind": "medium", "combined_verdict": "candidate_win"},
            {"request_id": "r4", "kind": "medium", "combined_verdict": "reference_win"},
            {"request_id": "only_a", "kind": "faq", "combined_verdict": "tie"},
        ]
    }
    report_b = {
        "pairs": [
            {"request_id": "r1", "kind": "faq", "combined_verdict": "candidate_win"},
            {"request_id": "r2", "kind": "faq", "combined_verdict": "tie"},
            {"request_id": "r3", "kind": "medium", "combined_verdict": "tie"},
            {"request_id": "r4", "kind": "medium", "combined_verdict": "tie"},
            {"request_id": "only_b", "kind": "faq", "combined_verdict": "candidate_win"},
        ]
    }

    cmp_a = compare_judge_reports(report_a, report_b, "judge_e2e", "judge_8b", seed=42)
    cmp_b = compare_judge_reports(report_a, report_b, "judge_e2e", "judge_8b", seed=42)
    assert cmp_a == cmp_b
    assert cmp_a["common_pairs"] == 4

    overall = cmp_a["overall"]
    # a: 1 win, 1 tie, 2 losses -> retention 0.50
    # b: 1 win, 3 ties, 0 losses -> retention 1.00
    assert (overall["a_wins"], overall["a_ties"], overall["a_losses"]) == (1, 1, 2)
    assert (overall["b_wins"], overall["b_ties"], overall["b_losses"]) == (1, 3, 0)
    assert overall["a_retention"] == pytest.approx(0.5)
    assert overall["b_retention"] == pytest.approx(1.0)
    assert overall["diff_b_minus_a"] == pytest.approx(0.5)
    assert overall["diff_ci_low"] <= overall["diff_b_minus_a"] <= overall["diff_ci_high"]
    # r1: loss->win (improved), r2: tie->tie (same), r3: win->tie (worse), r4: loss->tie (improved)
    assert overall["improved"] == 2
    assert overall["worse"] == 1
    assert overall["same"] == 1

    assert cmp_a["by_kind"]["faq"]["improved"] == 1
    assert cmp_a["by_kind"]["faq"]["same"] == 1
    assert cmp_a["by_kind"]["medium"]["improved"] == 1
    assert cmp_a["by_kind"]["medium"]["worse"] == 1
