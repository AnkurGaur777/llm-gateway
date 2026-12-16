import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from gateway.config import load_settings

LABELS = ("candidate", "tie", "reference")
_JUDGE_TO_LABEL = {
    "candidate_win": "candidate",
    "reference_win": "reference",
    "tie": "tie",
}


def compute_agreement(
    human_labels: list[str], judge_labels: list[str]
) -> dict[str, Any]:
    """Compute raw agreement, non-tie agreement, confusion matrix, and Cohen's kappa."""
    if len(human_labels) != len(judge_labels):
        raise ValueError("human_labels and judge_labels must have equal length")
    total = len(human_labels)
    if total == 0:
        raise ValueError("No labelled rows to score")

    raw_matches = sum(1 for h, j in zip(human_labels, judge_labels) if h == j)
    raw_agreement = round(raw_matches / total, 6)

    non_tie = [
        (h, j) for h, j in zip(human_labels, judge_labels) if h != "tie" and j != "tie"
    ]
    non_tie_agreement = (
        round(sum(1 for h, j in non_tie if h == j) / len(non_tie), 6)
        if non_tie
        else None
    )

    confusion: dict[str, dict[str, int]] = {
        h: {j: 0 for j in LABELS} for h in LABELS
    }
    for h, j in zip(human_labels, judge_labels):
        confusion[h][j] += 1

    p_o = raw_matches / total
    p_e = sum(
        (sum(confusion[c][j] for j in LABELS) / total)
        * (sum(confusion[h][c] for h in LABELS) / total)
        for c in LABELS
    )
    if abs(1.0 - p_e) < 1e-12:
        kappa = 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)

    return {
        "labelled_rows": total,
        "non_tie_rows": len(non_tie),
        "raw_agreement": raw_agreement,
        "agreement_excluding_ties": non_tie_agreement,
        "cohens_kappa": round(float(kappa), 6),
        "confusion": confusion,
    }


def evaluate_human_agreement(
    judge_json_path: Path, key_path: Path, labels_csv_path: Path
) -> dict[str, Any]:
    """Load filled human labels, map through blind key, and compare to judge verdicts."""
    judge_report = json.loads(judge_json_path.read_text(encoding="utf-8"))
    key_map = json.loads(key_path.read_text(encoding="utf-8"))
    judge_by_id = {
        str(item["request_id"]): _JUDGE_TO_LABEL[str(item["combined_verdict"])]
        for item in judge_report["pairs"]
    }

    human_labels: list[str] = []
    judge_labels: list[str] = []
    with labels_csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            verdict = str(row.get("human_verdict") or "").strip().lower()
            if not verdict:
                continue
            if verdict not in {"a", "b", "tie"}:
                raise ValueError(
                    f"Invalid human_verdict {verdict!r} for {row.get('request_id')}"
                )
            req_id = str(row["request_id"])
            if req_id not in key_map or req_id not in judge_by_id:
                continue
            mapped = "tie" if verdict == "tie" else str(key_map[req_id][verdict])
            human_labels.append(mapped)
            judge_labels.append(judge_by_id[req_id])

    return compute_agreement(human_labels, judge_labels)


def print_agreement(stats: dict[str, Any]) -> None:
    """Print agreement metrics, Cohen's kappa, and the confusion table."""
    print(f"Labelled rows used: {stats['labelled_rows']}")
    print(f"Raw agreement: {stats['raw_agreement']:.4f}")
    non_tie = stats["agreement_excluding_ties"]
    non_tie_str = f"{non_tie:.4f}" if non_tie is not None else "N/A"
    print(
        f"Agreement excluding ties (n={stats['non_tie_rows']}): {non_tie_str}"
    )
    print(f"Cohen's kappa: {stats['cohens_kappa']:.4f}")
    print("\nConfusion table (rows=human, cols=judge):")
    df = pd.DataFrame.from_dict(stats["confusion"], orient="index")[list(LABELS)]
    print(df.to_string())


def _resolve_judge_paths(
    judge_out: str, results_dir: Path, root_dir: Path
) -> tuple[Path, Path]:
    candidate = Path(judge_out)
    if candidate.suffix == ".json":
        json_path = candidate if candidate.is_absolute() else root_dir / candidate
        key_path = json_path.with_suffix(".human_key.json")
        return json_path, key_path
    return (
        results_dir / f"{judge_out}.json",
        results_dir / f"{judge_out}.human_key.json",
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute human vs LLM-judge agreement and Cohen's kappa."
    )
    parser.add_argument("--judge-out", type=str, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    """Compare human-labelled blind CSV against combined judge verdicts."""
    args = _parse_args()
    cfg = load_settings()
    json_path, key_path = _resolve_judge_paths(
        args.judge_out, cfg.judge.results_dir, cfg.root_dir
    )
    labels_path = (
        args.labels if args.labels.is_absolute() else cfg.root_dir / args.labels
    )

    for path in (json_path, key_path, labels_path):
        if not path.exists():
            raise SystemExit(f"Required file not found: {path}")

    stats = evaluate_human_agreement(json_path, key_path, labels_path)
    print_agreement(stats)


if __name__ == "__main__":
    main()
