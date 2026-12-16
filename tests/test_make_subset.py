from eval.make_subset import build_subset


def test_build_subset_filters_and_preserves_order_and_fields() -> None:
    """Verify subset keeps only judged ids in original order with all fields intact."""
    workload = [
        {"request_id": "r3", "kind": "hard", "prompt": "q3", "extra": 3},
        {"request_id": "r1", "kind": "faq", "prompt": "q1", "extra": 1},
        {"request_id": "r2", "kind": "medium", "prompt": "q2", "extra": 2},
    ]
    judge_rows = [
        {"request_id": "r2", "order": "cand_first"},
        {"request_id": "r3", "order": "ref_first"},
        {"request_id": "r2", "order": "ref_first"},
    ]

    subset = build_subset(workload, judge_rows)
    assert subset == [
        {"request_id": "r3", "kind": "hard", "prompt": "q3", "extra": 3},
        {"request_id": "r2", "kind": "medium", "prompt": "q2", "extra": 2},
    ]
