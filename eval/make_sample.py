import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml


def load_seed(settings_path: Path) -> int:
    """Load the project random seed from settings.yaml."""
    with settings_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return int(cfg["seed"])


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load records from a JSONL file."""
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _allocate_by_kind(
    groups: dict[str, list[int]], sample_size: int
) -> dict[str, int]:
    total = sum(len(idxs) for idxs in groups.values())
    exact = {
        kind: (len(idxs) / total) * sample_size for kind, idxs in groups.items()
    }
    alloc = {kind: min(len(groups[kind]), int(val)) for kind, val in exact.items()}
    remainder = sample_size - sum(alloc.values())

    ranked = sorted(
        groups.keys(),
        key=lambda k: (exact[k] - int(exact[k]), k),
        reverse=True,
    )
    for kind in ranked:
        if remainder <= 0:
            break
        if alloc[kind] < len(groups[kind]):
            alloc[kind] += 1
            remainder -= 1
    return alloc


def stratified_sample(
    records: list[dict[str, Any]], sample_size: int, seed: int
) -> list[dict[str, Any]]:
    """Select a stratified sample proportional to kind while preserving original order."""
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    if sample_size >= len(records):
        return list(records)

    groups: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(records):
        groups[str(row["kind"])].append(idx)

    rng = random.Random(seed)
    alloc = _allocate_by_kind(groups, sample_size)
    chosen_indices: list[int] = []
    for kind in sorted(groups.keys()):
        chosen_indices.extend(rng.sample(groups[kind], alloc[kind]))

    chosen_indices.sort()
    return [records[idx] for idx in chosen_indices]


def save_sample(
    records: list[dict[str, Any]],
    source_path: Path,
    sample_size: int,
    seed: int,
) -> tuple[Path, Path]:
    """Write stratified sample JSONL and summary JSON beside the source workload."""
    sample_path = source_path.with_name(
        f"{source_path.stem}.sample{sample_size}.jsonl"
    )
    summary_path = source_path.with_name(
        f"{source_path.stem}.sample{sample_size}.summary.json"
    )

    with sample_path.open("w", encoding="utf-8") as fh:
        for row in records:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts = Counter(str(row["kind"]) for row in records)
    summary = {
        "source_workload": source_path.as_posix(),
        "sample_size": len(records),
        "seed": seed,
        "counts_by_kind": dict(counts),
    }
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    return sample_path, summary_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a stratified sample from a workload JSONL."
    )
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--size", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    """Create a deterministic stratified sample from a workload JSONL."""
    args = _parse_args()
    root = Path(__file__).resolve().parent.parent
    seed = load_seed(root / "configs" / "settings.yaml")

    workload_path = (
        args.workload if args.workload.is_absolute() else root / args.workload
    )
    records = load_jsonl(workload_path)
    sampled = stratified_sample(records, args.size, seed)
    sample_path, summary_path = save_sample(sampled, workload_path, args.size, seed)

    counts = Counter(str(row["kind"]) for row in sampled)
    print(f"Wrote {len(sampled)} requests to {sample_path}")
    print(f"Summary written to {summary_path}: {dict(counts)}")


if __name__ == "__main__":
    main()
