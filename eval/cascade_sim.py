import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.score import extract_number, percentile, score_hard_row

ORACLE_POLICY_NAME = "oracle (unreachable upper bound)"

_CSV_FIELDS = [
    "policy",
    "requests",
    "accuracy",
    "accuracy_ci_low",
    "accuracy_ci_high",
    "diff_vs_hosted",
    "diff_vs_hosted_ci_low",
    "diff_vs_hosted_ci_high",
    "escalation_rate",
    "accepted_count",
    "accepted_accuracy",
    "false_accepts",
    "cost_per_1k_requests_usd",
    "mean_latency_ms",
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


def _index_latest(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        latest[str(row["request_id"])] = row
    return latest


def join_hard_with_samples(
    workload_rows: list[dict[str, Any]],
    sample_rows: list[dict[str, Any]],
    local_rows: list[dict[str, Any]],
    hosted_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Join hard requests having ok rows in both baselines and complete ok samples."""
    hard_rows = [row for row in workload_rows if row.get("kind") == "hard"]
    local_by_id = _index_latest(local_rows)
    hosted_by_id = _index_latest(hosted_rows)

    latest_samples: dict[tuple[str, int], dict[str, Any]] = {}
    for row in sample_rows:
        latest_samples[(str(row["request_id"]), int(row["sample_index"]))] = row

    samples_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (req_id, sample_idx), row in sorted(latest_samples.items()):
        if row.get("status") == "ok":
            samples_by_id[req_id].append(row)

    expected_samples = max((len(v) for v in samples_by_id.values()), default=0)
    if expected_samples == 0:
        return [], len(hard_rows)

    joined: list[dict[str, Any]] = []
    for row in hard_rows:
        req_id = str(row["request_id"])
        local = local_by_id.get(req_id)
        hosted = hosted_by_id.get(req_id)
        samples = samples_by_id.get(req_id, [])
        if (
            local is not None
            and hosted is not None
            and local.get("status") == "ok"
            and hosted.get("status") == "ok"
            and len(samples) == expected_samples
        ):
            joined.append(
                {
                    "request_id": req_id,
                    "reference": str(row["reference"]),
                    "local": local,
                    "hosted": hosted,
                    "samples": samples,
                }
            )

    return joined, len(hard_rows) - len(joined)


def _cluster_numbers(
    numbers: list[float | None], tolerance: float
) -> list[tuple[float, int]]:
    clusters: list[list[float]] = []
    for num in numbers:
        if num is None:
            continue
        placed = False
        for group in clusters:
            if abs(group[0] - num) <= tolerance:
                group.append(num)
                placed = True
                break
        if not placed:
            clusters.append([num])
    return sorted(
        ((group[0], len(group)) for group in clusters),
        key=lambda pair: pair[1],
        reverse=True,
    )


def decide_consistency(
    answers: list[dict[str, Any]], tolerance: float = 1e-6
) -> tuple[bool, float | None]:
    """Accept local majority if at least 2 answers agree uniquely; else escalate."""
    extracted = [extract_number(str(ans.get("content") or "")) for ans in answers]
    clusters = _cluster_numbers(extracted, tolerance)
    if not clusters:
        return False, None

    required = max(2, (len(answers) // 2) + 1)
    top_val, top_count = clusters[0]
    if top_count < required:
        return False, None
    if len(clusters) > 1 and clusters[1][1] == top_count:
        return False, None
    return True, top_val


def decide_unanimous(
    answers: list[dict[str, Any]], tolerance: float = 1e-6
) -> tuple[bool, float | None]:
    """Accept local only when every answer produces the same extracted number."""
    extracted = [extract_number(str(ans.get("content") or "")) for ans in answers]
    if any(num is None for num in extracted):
        return False, None
    clusters = _cluster_numbers(extracted, tolerance)
    if len(clusters) == 1 and clusters[0][1] == len(answers):
        return True, clusters[0][0]
    return False, None


def _is_number_correct(
    num: float | None, reference: str, tolerance: float
) -> bool:
    if num is None:
        return False
    ref_num = float(reference.replace(",", "").strip())
    return abs(num - ref_num) <= tolerance


def _evaluate_policy_outcomes(
    policy_name: str,
    joined: list[dict[str, Any]],
    tolerance: float,
) -> tuple[dict[str, Any], list[bool]]:
    correct_flags: list[bool] = []
    escalated_flags: list[bool] = []
    latencies: list[float] = []
    total_cost = 0.0
    false_accepts = 0

    for item in joined:
        local = item["local"]
        hosted = item["hosted"]
        samples = item["samples"]
        ref = item["reference"]
        all_local = [local, *samples]

        if policy_name == "always_local":
            escalated = False
            chosen_num = extract_number(str(local.get("content") or ""))
            latency = float(local.get("latency_ms", 0.0))
        elif policy_name == "always_hosted":
            escalated = True
            chosen_num = extract_number(str(hosted.get("content") or ""))
            latency = float(hosted.get("latency_ms", 0.0))
        elif policy_name == "cascade_format":
            local_num = extract_number(str(local.get("content") or ""))
            if local_num is not None:
                escalated = False
                chosen_num = local_num
                latency = float(local.get("latency_ms", 0.0))
            else:
                escalated = True
                chosen_num = extract_number(str(hosted.get("content") or ""))
                latency = float(local.get("latency_ms", 0.0)) + float(
                    hosted.get("latency_ms", 0.0)
                )
        elif policy_name == "cascade_consistency":
            accepted, agreed_num = decide_consistency(all_local, tolerance)
            local_lat = sum(float(ans.get("latency_ms", 0.0)) for ans in all_local)
            if accepted:
                escalated = False
                chosen_num = agreed_num
                latency = local_lat
            else:
                escalated = True
                chosen_num = extract_number(str(hosted.get("content") or ""))
                latency = local_lat + float(hosted.get("latency_ms", 0.0))
        elif policy_name == "cascade_unanimous":
            accepted, agreed_num = decide_unanimous(all_local, tolerance)
            local_lat = sum(float(ans.get("latency_ms", 0.0)) for ans in all_local)
            if accepted:
                escalated = False
                chosen_num = agreed_num
                latency = local_lat
            else:
                escalated = True
                chosen_num = extract_number(str(hosted.get("content") or ""))
                latency = local_lat + float(hosted.get("latency_ms", 0.0))
        elif policy_name == ORACLE_POLICY_NAME:
            local_label, local_num = score_hard_row(local, ref, tolerance)
            if local_label == "correct":
                escalated = False
                chosen_num = local_num
                latency = float(local.get("latency_ms", 0.0))
            else:
                escalated = True
                chosen_num = extract_number(str(hosted.get("content") or ""))
                latency = float(local.get("latency_ms", 0.0)) + float(
                    hosted.get("latency_ms", 0.0)
                )
        else:
            raise ValueError(f"Unknown cascade policy: {policy_name}")

        is_correct = _is_number_correct(chosen_num, ref, tolerance)
        correct_flags.append(is_correct)
        escalated_flags.append(escalated)
        latencies.append(latency)
        if escalated:
            total_cost += float(hosted.get("cost_usd", 0.0))
        elif not is_correct:
            false_accepts += 1

    total = len(joined)
    escalated_count = sum(1 for flag in escalated_flags if flag)
    accepted_count = total - escalated_count
    accepted_correct = sum(
        1
        for ok, esc in zip(correct_flags, escalated_flags)
        if not esc and ok
    )

    row = {
        "policy": policy_name,
        "requests": total,
        "accuracy": round(sum(correct_flags) / total, 6) if total else 0.0,
        "escalation_rate": round(escalated_count / total, 6) if total else 0.0,
        "accepted_count": accepted_count,
        "accepted_accuracy": (
            round(accepted_correct / accepted_count, 6) if accepted_count else None
        ),
        "false_accepts": false_accepts,
        "cost_per_1k_requests_usd": (
            round((total_cost / total) * 1000.0, 6) if total else 0.0
        ),
        "mean_latency_ms": round(sum(latencies) / total, 2) if total else 0.0,
        "p95_latency_ms": round(percentile(latencies, 95.0), 2),
    }
    return row, correct_flags


def bootstrap_ci(
    correct_flags: list[bool],
    hosted_flags: list[bool],
    indices: np.ndarray,
) -> dict[str, float]:
    """Compute paired 95% bootstrap CIs for accuracy and difference vs always_hosted."""
    pol_arr = np.asarray(correct_flags, dtype=float)
    host_arr = np.asarray(hosted_flags, dtype=float)

    pol_samples = pol_arr[indices].mean(axis=1)
    host_samples = host_arr[indices].mean(axis=1)
    diff_samples = pol_samples - host_samples

    acc_low, acc_high = np.percentile(pol_samples, [2.5, 97.5])
    diff_low, diff_high = np.percentile(diff_samples, [2.5, 97.5])
    point_diff = float(pol_arr.mean() - host_arr.mean())

    return {
        "accuracy_ci_low": round(float(acc_low), 6),
        "accuracy_ci_high": round(float(acc_high), 6),
        "diff_vs_hosted": round(point_diff, 6),
        "diff_vs_hosted_ci_low": round(float(diff_low), 6),
        "diff_vs_hosted_ci_high": round(float(diff_high), 6),
    }


def run_cascade_simulation(
    workload_rows: list[dict[str, Any]],
    sample_rows: list[dict[str, Any]],
    local_rows: list[dict[str, Any]],
    hosted_rows: list[dict[str, Any]],
    seed: int = 42,
    n_resamples: int = 1000,
    tolerance: float = 1e-6,
    workload_label: str = "",
) -> dict[str, Any]:
    """Evaluate all cascade policies and paired bootstrap CIs on hard requests."""
    joined, excluded = join_hard_with_samples(
        workload_rows, sample_rows, local_rows, hosted_rows
    )
    if not joined:
        raise ValueError("No hard requests with complete ok baselines and samples")

    policy_names = [
        "always_local",
        "always_hosted",
        "cascade_format",
        "cascade_consistency",
        "cascade_unanimous",
        ORACLE_POLICY_NAME,
    ]

    raw_rows: list[dict[str, Any]] = []
    flags_by_policy: dict[str, list[bool]] = {}
    for name in policy_names:
        row, flags = _evaluate_policy_outcomes(name, joined, tolerance)
        raw_rows.append(row)
        flags_by_policy[name] = flags

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(joined), size=(n_resamples, len(joined)))
    hosted_flags = flags_by_policy["always_hosted"]

    policies = []
    for row in raw_rows:
        ci = bootstrap_ci(flags_by_policy[row["policy"]], hosted_flags, indices)
        policies.append({**row, **ci})

    return {
        "workload": workload_label,
        "joined_hard_requests": len(joined),
        "excluded_hard_requests": excluded,
        "samples_per_request_total": 1 + len(joined[0]["samples"]),
        "bootstrap_resamples": n_resamples,
        "seed": seed,
        "policies": policies,
    }


def save_outputs(
    report: dict[str, Any], results_dir: Path, out_name: str
) -> tuple[Path, Path, Path]:
    """Write cascade JSON, CSV, and cost-vs-accuracy PNG plot."""
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"{out_name}.json"
    csv_path = results_dir / f"{out_name}.csv"
    plot_path = results_dir / f"{out_name}.png"

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")

    policies = report["policies"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(policies)

    save_plot(policies, plot_path)
    return json_path, csv_path, plot_path


def save_plot(policies: list[dict[str, Any]], plot_path: Path) -> None:
    """Plot cost per 1000 hard requests against accuracy with latency labels."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for row in policies:
        x = float(row["cost_per_1k_requests_usd"])
        y = float(row["accuracy"])
        y_err = [
            [max(0.0, y - float(row["accuracy_ci_low"]))],
            [max(0.0, float(row["accuracy_ci_high"]) - y)],
        ]
        name = str(row["policy"])
        marker = "*" if name == ORACLE_POLICY_NAME else "o"
        ax.errorbar(
            [x],
            [y],
            yerr=y_err,
            fmt=marker,
            capsize=4,
            markersize=10 if marker == "*" else 7,
            label=name,
        )
        ax.annotate(
            f"{name}\n({row['mean_latency_ms']:.0f}ms avg, p95 {row['p95_latency_ms']:.0f}ms)",
            (x, y),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )

    ax.set_title("Cascade Cost vs Hard Accuracy (with 95% Bootstrap CI)")
    ax.set_xlabel("Estimated Cost per 1,000 Hard Requests (USD)")
    ax.set_ylabel("Hard Accuracy")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def print_report(report: dict[str, Any]) -> None:
    """Print joined hard count and cascade policy summary table."""
    print(
        f"Joined hard requests: {report['joined_hard_requests']} "
        f"(excluded {report['excluded_hard_requests']}; "
        f"answers per request={report['samples_per_request_total']}; "
        f"bootstrap={report['bootstrap_resamples']} resamples, seed={report['seed']})"
    )
    df = pd.DataFrame(report["policies"]).astype(object).fillna("-")
    print(df.to_string(index=False))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate cascade policies on hard requests."
    )
    parser.add_argument(
        "--workload",
        type=Path,
        default=Path("data/workloads/default.sample500.jsonl"),
    )
    parser.add_argument("--samples-run", type=str, required=True)
    parser.add_argument("--local-run", type=str, default="baseline_b_local")
    parser.add_argument("--hosted-run", type=str, default="baseline_a_strong")
    parser.add_argument("--out", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    """Load workload, samples, and baselines, run cascade simulation, and save outputs."""
    args = _parse_args()
    cfg = load_yaml(_ROOT / "configs" / "settings.yaml")
    runs_dir = _ROOT / str(cfg["score"]["runs_dir"])
    results_dir = _ROOT / str(cfg["cascade"]["results_dir"])
    tolerance = float(cfg["score"]["numeric_tolerance"])
    seed = int(cfg["seed"])
    n_resamples = int(cfg["cascade"]["bootstrap_resamples"])

    workload_path = (
        args.workload if args.workload.is_absolute() else _ROOT / args.workload
    )
    samples_path = runs_dir / f"{args.samples_run}.jsonl"
    local_path = runs_dir / f"{args.local_run}.jsonl"
    hosted_path = runs_dir / f"{args.hosted_run}.jsonl"
    for path in (workload_path, samples_path, local_path, hosted_path):
        if not path.exists():
            raise SystemExit(f"Required input file not found: {path}")

    report = run_cascade_simulation(
        workload_rows=load_jsonl(workload_path),
        sample_rows=load_jsonl(samples_path),
        local_rows=load_jsonl(local_path),
        hosted_rows=load_jsonl(hosted_path),
        seed=seed,
        n_resamples=n_resamples,
        tolerance=tolerance,
        workload_label=workload_path.as_posix(),
    )
    save_outputs(report, results_dir, args.out)
    print_report(report)


if __name__ == "__main__":
    main()
