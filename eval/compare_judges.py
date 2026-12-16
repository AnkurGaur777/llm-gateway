import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from gateway.config import load_settings

_VERDICT_SCORE = {
    "reference_win": 0,
    "tie": 1,
    "candidate_win": 2,
}


def _count_outcomes(pairs: list[dict[str, Any]]) -> tuple[int, int, int, float]:
    wins = sum(1 for p in pairs if p["combined_verdict"] == "candidate_win")
    ties = sum(1 for p in pairs if p["combined_verdict"] == "tie")
    losses = sum(1 for p in pairs if p["combined_verdict"] == "reference_win")
    retention = round((wins + ties) / len(pairs), 6) if pairs else 0.0
    return wins, ties, losses, retention


def bootstrap_diff_ci(
    ret_a: list[float],
    ret_b: list[float],
    n_resamples: int,
    seed: int,
) -> tuple[float, float, float]:
    """Compute paired quality retention difference (b - a) and 95% bootstrap CI."""
    if not ret_a:
        return 0.0, 0.0, 0.0
    arr_a = np.asarray(ret_a, dtype=float)
    arr_b = np.asarray(ret_b, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(arr_a), size=(n_resamples, len(arr_a)))
    diffs = arr_b[indices].mean(axis=1) - arr_a[indices].mean(axis=1)
    low, high = np.percentile(diffs, [2.5, 97.5])
    point = float(arr_b.mean() - arr_a.mean())
    return round(point, 6), round(float(low), 6), round(float(high), 6)


def _summarize_slice(
    pairs_a: list[dict[str, Any]],
    pairs_b: list[dict[str, Any]],
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    a_wins, a_ties, a_losses, a_ret = _count_outcomes(pairs_a)
    b_wins, b_ties, b_losses, b_ret = _count_outcomes(pairs_b)

    ret_a = [
        1.0 if p["combined_verdict"] in ("candidate_win", "tie") else 0.0
        for p in pairs_a
    ]
    ret_b = [
        1.0 if p["combined_verdict"] in ("candidate_win", "tie") else 0.0
        for p in pairs_b
    ]
    diff, ci_low, ci_high = bootstrap_diff_ci(ret_a, ret_b, n_resamples, seed)

    improved = 0
    worse = 0
    same = 0
    for pa, pb in zip(pairs_a, pairs_b):
        sa = _VERDICT_SCORE[str(pa["combined_verdict"])]
        sb = _VERDICT_SCORE[str(pb["combined_verdict"])]
        if sb > sa:
            improved += 1
        elif sb < sa:
            worse += 1
        else:
            same += 1

    return {
        "pairs": len(pairs_a),
        "a_wins": a_wins,
        "a_ties": a_ties,
        "a_losses": a_losses,
        "a_retention": a_ret,
        "b_wins": b_wins,
        "b_ties": b_ties,
        "b_losses": b_losses,
        "b_retention": b_ret,
        "diff_b_minus_a": diff,
        "diff_ci_low": ci_low,
        "diff_ci_high": ci_high,
        "improved": improved,
        "worse": worse,
        "same": same,
    }


def compare_judge_reports(
    report_a: dict[str, Any],
    report_b: dict[str, Any],
    name_a: str,
    name_b: str,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare two judge reports on shared request_ids with paired bootstrap CI."""
    b_by_id = {str(p["request_id"]): p for p in report_b["pairs"]}
    shared_a: list[dict[str, Any]] = []
    shared_b: list[dict[str, Any]] = []
    for pa in report_a["pairs"]:
        req_id = str(pa["request_id"])
        pb = b_by_id.get(req_id)
        if pb is not None:
            shared_a.append(pa)
            shared_b.append(pb)

    if not shared_a:
        raise ValueError("No overlapping request_ids between judge reports")

    by_kind_a: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_kind_b: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pa, pb in zip(shared_a, shared_b):
        kind = str(pa["kind"])
        by_kind_a[kind].append(pa)
        by_kind_b[kind].append(pb)

    by_kind = {
        kind: _summarize_slice(by_kind_a[kind], by_kind_b[kind], n_resamples, seed)
        for kind in sorted(by_kind_a.keys())
    }
    overall = _summarize_slice(shared_a, shared_b, n_resamples, seed)

    return {
        "a_name": name_a,
        "b_name": name_b,
        "common_pairs": len(shared_a),
        "bootstrap_resamples": n_resamples,
        "seed": seed,
        "by_kind": by_kind,
        "overall": overall,
    }


def print_comparison(comparison: dict[str, Any]) -> None:
    """Print per-kind and overall paired comparison table."""
    print(
        f"Comparing a={comparison['a_name']} vs b={comparison['b_name']} "
        f"(common pairs={comparison['common_pairs']})"
    )
    rows = [
        {"scope": kind, **metrics}
        for kind, metrics in comparison["by_kind"].items()
    ]
    rows.append({"scope": "overall", **comparison["overall"]})
    print(pd.DataFrame(rows).to_string(index=False))


def _load_seed(settings_path: Path) -> int:
    with settings_path.open("r", encoding="utf-8") as fh:
        return int(yaml.safe_load(fh)["seed"])


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two judge reports on common request_ids."
    )
    parser.add_argument("--a", type=str, required=True)
    parser.add_argument("--b", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    """Load two judge JSON reports, compare on shared pairs, and write output JSON."""
    args = _parse_args()
    cfg = load_settings()
    results_dir = cfg.judge.results_dir

    path_a = results_dir / f"{args.a}.json"
    path_b = results_dir / f"{args.b}.json"
    for path in (path_a, path_b):
        if not path.exists():
            raise SystemExit(f"Judge report not found: {path}")

    report_a = json.loads(path_a.read_text(encoding="utf-8"))
    report_b = json.loads(path_b.read_text(encoding="utf-8"))
    seed = _load_seed(cfg.root_dir / "configs" / "settings.yaml")

    comparison = compare_judge_reports(
        report_a=report_a,
        report_b=report_b,
        name_a=args.a,
        name_b=args.b,
        n_resamples=cfg.judge.bootstrap_resamples,
        seed=seed,
    )
    out_path = results_dir / f"{args.out}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(comparison, fh, indent=2)
        fh.write("\n")

    print_comparison(comparison)


if __name__ == "__main__":
    main()
