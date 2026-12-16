import argparse
import json
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from gateway.config import load_settings


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load JSONL records from disk."""
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def build_subset(
    workload_rows: list[dict[str, Any]], judge_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Filter workload rows to request_ids present in judge_rows, keeping original order."""
    keep_ids = {str(row["request_id"]) for row in judge_rows}
    return [row for row in workload_rows if str(row["request_id"]) in keep_ids]


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    """Write records to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a workload subset matching request_ids from a judge run."
    )
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--judge-out", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    """Create data/workloads/<out>.jsonl matching judged request_ids."""
    args = _parse_args()
    cfg = load_settings()

    workload_path = (
        args.workload if args.workload.is_absolute() else cfg.root_dir / args.workload
    )
    judge_path = cfg.judge.results_dir / f"{args.judge_out}.jsonl"
    for path in (workload_path, judge_path):
        if not path.exists():
            raise SystemExit(f"Required input file not found: {path}")

    subset = build_subset(load_jsonl(workload_path), load_jsonl(judge_path))
    out_path = cfg.root_dir / "data" / "workloads" / f"{args.out}.jsonl"
    write_jsonl(subset, out_path)
    print(f"Wrote {len(subset)} requests to {out_path}")


if __name__ == "__main__":
    main()
