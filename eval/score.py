import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(?:[+-]?\$|\$[+-]|[+-])?"
    r"(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)%?"
)
_ANSWER_LINE_RE = re.compile(
    r"^\s*(?:\*{1,2})?(?:final\s+answer|answer)\b[:\s*]*(.+)$",
    re.IGNORECASE | re.MULTILINE,
)
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_THIN_SPACE_THOUSANDS_RE = re.compile(
    r"(?<=\d)[\u2009\u202f\u00a0](?=\d{3}(?!\d))"
)
_INCOMPLETE_STATUSES = ("truncated", "empty", "error")
_CSV_FIELDS = [
    "scope",
    "run",
    "kind",
    "requests",
    "ok",
    "truncated",
    "empty",
    "error",
    "completion_rate",
    "accuracy_scorable",
    "accuracy_including_incomplete",
    "avg_prompt_tokens",
    "avg_completion_tokens",
    "total_cost_usd",
    "cost_per_1k_requests_usd",
    "p50_latency_ms",
    "p95_latency_ms",
]


def load_yaml(path: Path) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load records from a JSONL file."""
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _find_matching_brace(text: str, start: int) -> int | None:
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    return pos if depth == 0 else None


def _strip_latex_command(text: str, prefix: str) -> str:
    result: list[str] = []
    idx = 0
    while True:
        start = text.find(prefix, idx)
        if start == -1:
            result.append(text[idx:])
            break
        result.append(text[idx:start])
        end = _find_matching_brace(text, start + len(prefix))
        if end is None:
            result.append(text[start:])
            break
        result.append(" ")
        idx = end
    return "".join(result)


def normalize_math_text(text: str) -> str:
    """Normalize LaTeX thousands separators, wrappers, spacing, and unicode spaces."""
    norm = text.replace("{,}", "").replace("\\$", "$")
    norm = _strip_latex_command(norm, "\\text{")
    norm = _strip_latex_command(norm, "\\mathrm{")
    for token in ("\\,", "\\;", "\\!", "\\ ", "~"):
        norm = norm.replace(token, "")
    return _THIN_SPACE_THOUSANDS_RE.sub("", norm)


def _extract_boxed_segments(text: str) -> list[str]:
    segments: list[str] = []
    marker = "\\boxed{"
    idx = 0
    while True:
        start = text.find(marker, idx)
        if start == -1:
            break
        content_start = start + len(marker)
        end = _find_matching_brace(text, content_start)
        if end is None:
            break
        segments.append(text[content_start : end - 1])
        idx = end
    return segments


def _parse_number_token(token: str) -> float | None:
    cleaned = token.replace(",", "").replace("$", "").replace("%", "").strip()
    try:
        value = float(cleaned)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _number_in_segment(segment: str, first: bool = True) -> float | None:
    matches = _NUMBER_RE.findall(segment)
    if not matches:
        return None
    ordered = matches if first else reversed(matches)
    for token in ordered:
        value = _parse_number_token(token)
        if value is not None:
            return value
    return None


def extract_number(text: str) -> float | None:
    """Extract the final numeric answer from boxed, answer-line, bold, or fallback text."""
    if not text or not text.strip():
        return None

    norm = normalize_math_text(text)

    for segment in reversed(_extract_boxed_segments(norm)):
        value = _number_in_segment(segment, first=True)
        if value is not None:
            return value

    for line in reversed(_ANSWER_LINE_RE.findall(norm)):
        value = _number_in_segment(line, first=True)
        if value is not None:
            return value

    for segment in reversed(_BOLD_RE.findall(norm)):
        value = _number_in_segment(segment, first=True)
        if value is not None:
            return value

    return _number_in_segment(norm, first=False)


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile in [0, 100]."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    frac = rank - low
    return float(ordered[low] + (ordered[high] - ordered[low]) * frac)


def index_matched_run(
    run_rows: list[dict[str, Any]], workload_by_id: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Keep latest record per request_id and filter to ids present in the workload."""
    latest: dict[str, dict[str, Any]] = {}
    for row in run_rows:
        req_id = str(row["request_id"])
        if req_id in workload_by_id:
            latest[req_id] = row
    return latest


def score_hard_row(
    row: dict[str, Any], reference: str, tolerance: float = 1e-6
) -> tuple[str, float | None]:
    """Grade one hard request as correct, incorrect, or incomplete."""
    if row.get("status") != "ok":
        return "incomplete", None

    extracted = extract_number(str(row.get("content") or ""))
    if extracted is None:
        return "incorrect", None

    ref_num = float(str(reference).replace(",", "").strip())
    label = "correct" if abs(extracted - ref_num) <= tolerance else "incorrect"
    return label, extracted


def _summarize_kind(
    items: list[tuple[dict[str, Any], str | None]], kind: str
) -> dict[str, Any]:
    total = len(items)
    ok_count = sum(1 for row, _ in items if row.get("status") == "ok")
    trunc_count = sum(1 for row, _ in items if row.get("status") == "truncated")
    empty_count = sum(1 for row, _ in items if row.get("status") == "empty")
    error_count = sum(
        1
        for row, _ in items
        if row.get("status") not in ("ok", "truncated", "empty")
    )

    completion_rate = round(ok_count / total, 6) if total else 0.0
    accuracy_scorable: float | None = None
    accuracy_inc: float | None = None
    if kind == "hard":
        correct = sum(1 for _, label in items if label == "correct")
        accuracy_scorable = round(correct / ok_count, 6) if ok_count else None
        accuracy_inc = round(correct / total, 6) if total else 0.0

    avg_prompt = (
        round(sum(int(row.get("prompt_tokens", 0)) for row, _ in items) / total, 2)
        if total
        else 0.0
    )
    avg_completion = (
        round(
            sum(int(row.get("completion_tokens", 0)) for row, _ in items) / total,
            2,
        )
        if total
        else 0.0
    )
    total_cost = sum(float(row.get("cost_usd", 0.0)) for row, _ in items)
    cost_per_1k = (total_cost / total) * 1000.0 if total else 0.0
    latencies = [float(row.get("latency_ms", 0.0)) for row, _ in items]

    return {
        "requests": total,
        "ok": ok_count,
        "truncated": trunc_count,
        "empty": empty_count,
        "error": error_count,
        "completion_rate": completion_rate,
        "accuracy_scorable": accuracy_scorable,
        "accuracy_including_incomplete": accuracy_inc,
        "avg_prompt_tokens": avg_prompt,
        "avg_completion_tokens": avg_completion,
        "total_cost_usd": round(total_cost, 6),
        "cost_per_1k_requests_usd": round(cost_per_1k, 6),
        "p50_latency_ms": round(percentile(latencies, 50.0), 2),
        "p95_latency_ms": round(percentile(latencies, 95.0), 2),
    }


def _evaluate_run_subset(
    matched: dict[str, dict[str, Any]],
    workload_by_id: dict[str, dict[str, Any]],
    allowed_ids: set[str] | None,
    tolerance: float,
) -> dict[str, dict[str, Any]]:
    by_kind: dict[str, list[tuple[dict[str, Any], str | None]]] = defaultdict(list)
    for req_id, row in matched.items():
        if allowed_ids is not None and req_id not in allowed_ids:
            continue
        w_item = workload_by_id[req_id]
        kind = str(w_item["kind"])
        label: str | None = None
        if kind == "hard":
            label, _ = score_hard_row(row, str(w_item["reference"]), tolerance)
        by_kind[kind].append((row, label))

    order = [k for k in ("faq", "medium", "hard") if k in by_kind]
    extras = sorted(k for k in by_kind if k not in order)
    return {
        kind: _summarize_kind(by_kind[kind], kind) for kind in [*order, *extras]
    }


def compare_runs(
    runs_data: dict[str, list[dict[str, Any]]],
    workload_rows: list[dict[str, Any]],
    workload_label: str = "",
    tolerance: float = 1e-6,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score and compare one or more runs against a workload, returning summary and details."""
    workload_by_id = {str(row["request_id"]): row for row in workload_rows}
    matched_by_run = {
        run_name: index_matched_run(rows, workload_by_id)
        for run_name, rows in runs_data.items()
    }

    details: list[dict[str, Any]] = []
    for run_name, matched in matched_by_run.items():
        for req_id in workload_by_id:
            if req_id not in matched:
                continue
            row = matched[req_id]
            w_item = workload_by_id[req_id]
            kind = str(w_item["kind"])
            status = str(row.get("status") or "error")
            if status not in ("ok", *_INCOMPLETE_STATUSES):
                status = "error"
            scored_label: str | None = None
            extracted_number: float | None = None
            if kind == "hard":
                scored_label, extracted_number = score_hard_row(
                    row, str(w_item["reference"]), tolerance
                )
            details.append(
                {
                    "request_id": req_id,
                    "run": run_name,
                    "kind": kind,
                    "status": status,
                    "scored_label": scored_label,
                    "extracted_number": extracted_number,
                }
            )

    full_metrics = {
        run_name: _evaluate_run_subset(matched, workload_by_id, None, tolerance)
        for run_name, matched in matched_by_run.items()
    }

    run_names = list(runs_data.keys())
    if matched_by_run:
        common_ids = set.intersection(
            *(set(matched.keys()) for matched in matched_by_run.values())
        )
    else:
        common_ids = set()

    report: dict[str, Any] = {
        "workload": workload_label,
        "runs": run_names,
        "common_set_size": len(common_ids),
        "full": full_metrics,
    }
    if len(run_names) > 1:
        report["common"] = {
            run_name: _evaluate_run_subset(
                matched, workload_by_id, common_ids, tolerance
            )
            for run_name, matched in matched_by_run.items()
        }

    return report, details


def report_to_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten comparison report metrics into long-form rows per scope, run, and kind."""
    rows: list[dict[str, Any]] = []
    scopes = ["full"]
    if "common" in report:
        scopes.append("common")

    for scope in scopes:
        for run_name, kinds in report[scope].items():
            for kind, metrics in kinds.items():
                rows.append({"scope": scope, "run": run_name, "kind": kind, **metrics})
    return rows


def save_outputs(
    report: dict[str, Any],
    details: list[dict[str, Any]],
    scores_dir: Path,
    out_name: str,
) -> tuple[Path, Path, Path]:
    """Write score JSON, long-form CSV, and per-request details JSONL."""
    scores_dir.mkdir(parents=True, exist_ok=True)
    json_path = scores_dir / f"{out_name}.json"
    csv_path = scores_dir / f"{out_name}.csv"
    details_path = scores_dir / f"{out_name}.details.jsonl"

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")

    rows = report_to_rows(report)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with details_path.open("w", encoding="utf-8") as fh:
        for item in details:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    return json_path, csv_path, details_path


def print_comparison(report: dict[str, Any]) -> None:
    """Print full and common-set comparison tables to the terminal."""
    rows = report_to_rows(report)
    if not rows:
        print("No matched requests found.")
        return

    df = pd.DataFrame(rows)
    for scope in ("full", "common"):
        subset = df[df["scope"] == scope]
        if subset.empty:
            continue
        title = (
            "Full matched set:"
            if scope == "full"
            else f"Common set (request_ids in all runs: {report['common_set_size']}):"
        )
        print(f"\n{title}")
        display = subset.drop(columns=["scope"]).astype(object).fillna("-")
        print(display.to_string(index=False))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score and compare gateway experiment runs."
    )
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--out", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    """Load runs and workload, score responses, and save comparison artifacts."""
    args = _parse_args()
    root = Path(__file__).resolve().parent.parent
    cfg = load_yaml(root / "configs" / "settings.yaml")
    score_cfg = cfg["score"]

    runs_dir = root / str(score_cfg["runs_dir"])
    scores_dir = root / str(score_cfg["scores_dir"])
    tolerance = float(score_cfg["numeric_tolerance"])

    workload_path = (
        args.workload if args.workload.is_absolute() else root / args.workload
    )
    workload_rows = load_jsonl(workload_path)

    runs_data: dict[str, list[dict[str, Any]]] = {}
    for run_name in args.runs:
        run_path = runs_dir / f"{run_name}.jsonl"
        if not run_path.exists():
            raise SystemExit(f"Run file not found: {run_path}")
        runs_data[run_name] = load_jsonl(run_path)

    report, details = compare_runs(
        runs_data=runs_data,
        workload_rows=workload_rows,
        workload_label=workload_path.as_posix(),
        tolerance=tolerance,
    )
    save_outputs(report, details, scores_dir, args.out)
    print_comparison(report)


if __name__ == "__main__":
    main()
