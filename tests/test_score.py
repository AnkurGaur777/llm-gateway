import csv
import json
from pathlib import Path

import pytest

from eval.score import (
    compare_runs,
    extract_number,
    percentile,
    save_outputs,
    score_hard_row,
)


def test_extract_number_formats_and_priority() -> None:
    """Verify extraction for commas, dollars, percents, decimals, boxed, and fallback."""
    assert extract_number("Total is 1,234,567.") == 1234567.0
    assert extract_number("Price: $42.50") == 42.5
    assert extract_number("Gain of 18.5% overall") == 18.5
    assert extract_number("Difference is -0.25") == -0.25
    assert extract_number(r"Step 10, so \boxed{$1,250} not 99") == 1250.0
    assert extract_number("Compute 10 + 5.\nFinal answer: $15\nCheck: 2") == 15.0
    assert extract_number("First 12 then 34.5") == 34.5
    assert extract_number("No digits present here") is None


def test_extract_number_latex_bold_and_unicode_spaces() -> None:
    """Verify extraction for LaTeX wrappers, bold segments, and narrow spaces."""
    assert extract_number(r"\boxed{140{,}000\ \text{gallons}}") == 140000.0
    assert extract_number(r"\boxed{\$3{,}600}") == 3600.0
    assert extract_number(r"\boxed{1{,}840\text{ chickens}}") == 1840.0
    assert extract_number("James will be **44 years old** after 5 years.") == 44.0
    assert extract_number("Total is 350\u202f000 units.") == 350000.0
    assert extract_number("Mass is **12\u2009500\u00a0\\mathrm{kg}** over 3 days.") == 12500.0
    assert extract_number("Cost is **$3,600 per month** for 12 months.") == 3600.0


def test_score_hard_row_labels() -> None:
    """Verify hard grading produces correct, incorrect, and incomplete labels."""
    assert score_hard_row({"status": "ok", "content": "Answer: 42"}, "42") == (
        "correct",
        42.0,
    )
    assert score_hard_row(
        {"status": "ok", "content": "42.0000001"}, "42", tolerance=1e-6
    ) == ("correct", 42.0000001)
    assert score_hard_row({"status": "ok", "content": "43"}, "42") == (
        "incorrect",
        43.0,
    )
    assert score_hard_row({"status": "ok", "content": "unknown"}, "42") == (
        "incorrect",
        None,
    )
    assert score_hard_row({"status": "truncated", "content": "42"}, "42") == (
        "incomplete",
        None,
    )


def test_compare_runs_common_set_and_incomplete_counts() -> None:
    """Verify unmatched ids are ignored and common-set restricts to shared ids."""
    workload = [
        {"request_id": "r1", "kind": "faq", "reference": "card_arrival"},
        {"request_id": "r2", "kind": "hard", "reference": "10"},
        {"request_id": "r3", "kind": "hard", "reference": "20"},
        {"request_id": "r4", "kind": "medium", "reference": "text"},
    ]
    run_full = [
        {"request_id": "r1", "status": "ok", "prompt_tokens": 10, "completion_tokens": 5, "cost_usd": 0.0, "latency_ms": 100.0},
        {"request_id": "r2", "status": "ok", "content": "Answer: 10", "prompt_tokens": 20, "completion_tokens": 10, "cost_usd": 0.001, "latency_ms": 200.0},
        {"request_id": "r3", "status": "truncated", "content": "20", "prompt_tokens": 20, "completion_tokens": 30, "cost_usd": 0.002, "latency_ms": 300.0},
        {"request_id": "r4", "status": "empty", "content": "", "prompt_tokens": 15, "completion_tokens": 0, "cost_usd": 0.0, "latency_ms": 150.0},
    ]
    run_partial = [
        {"request_id": "r1", "status": "ok", "prompt_tokens": 10, "completion_tokens": 5, "cost_usd": 0.0, "latency_ms": 50.0},
        {"request_id": "r2", "status": "ok", "content": "99", "prompt_tokens": 20, "completion_tokens": 10, "cost_usd": 0.002, "latency_ms": 80.0},
        {"request_id": "missing_from_workload", "status": "ok", "content": "1"},
    ]

    report, details = compare_runs(
        {"full_run": run_full, "partial_run": run_partial},
        workload,
    )

    assert report["common_set_size"] == 2
    assert report["full"]["full_run"]["hard"]["requests"] == 2
    assert report["full"]["full_run"]["hard"]["accuracy_scorable"] == 1.0
    assert report["full"]["full_run"]["hard"]["accuracy_including_incomplete"] == 0.5
    assert report["full"]["full_run"]["medium"]["empty"] == 1
    assert report["full"]["full_run"]["medium"]["completion_rate"] == 0.0

    assert report["common"]["full_run"]["hard"]["requests"] == 1
    assert report["common"]["partial_run"]["hard"]["requests"] == 1
    assert report["common"]["partial_run"]["hard"]["accuracy_scorable"] == 0.0
    assert len(details) == 6


def test_percentile_calculation() -> None:
    """Verify linear-interpolated p50 and p95 percentiles."""
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert percentile(values, 50.0) == pytest.approx(30.0)
    assert percentile(values, 95.0) == pytest.approx(48.0)
    assert percentile([42.0], 95.0) == 42.0
    assert percentile([], 50.0) == 0.0


def test_save_outputs_writes_json_csv_and_details(tmp_path: Path) -> None:
    """Verify score outputs write JSON, CSV, and details JSONL files."""
    workload = [{"request_id": "r1", "kind": "hard", "reference": "5"}]
    runs = {
        "local": [
            {
                "request_id": "r1",
                "status": "ok",
                "content": "5",
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "cost_usd": 0.0,
                "latency_ms": 25.0,
            }
        ]
    }
    report, details = compare_runs(runs, workload)
    json_path, csv_path, details_path = save_outputs(
        report, details, tmp_path, "cmp"
    )

    assert json.loads(json_path.read_text(encoding="utf-8"))["common_set_size"] == 1
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 1
    assert csv_rows[0]["run"] == "local"
    assert csv_rows[0]["kind"] == "hard"
    detail_lines = details_path.read_text(encoding="utf-8").splitlines()
    assert len(detail_lines) == 1
    assert json.loads(detail_lines[0])["scored_label"] == "correct"
