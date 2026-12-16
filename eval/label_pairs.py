import argparse
import csv
import ctypes
import shutil
import sys
from pathlib import Path
from typing import Callable

import yaml

MAX_DISPLAY_CHARS = 1500
_ROOT = Path(__file__).resolve().parent.parent


def configure_utf8_console() -> None:
    """Set Windows console and stdio streams to UTF-8 when supported."""
    if sys.platform == "win32":
        try:
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            ctypes.windll.kernel32.SetConsoleCP(65001)
        except Exception:
            pass
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def load_results_dir(settings_path: Path) -> Path:
    """Read judge.results_dir from settings.yaml."""
    with settings_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    raw = str(cfg["judge"]["results_dir"])
    path = Path(raw)
    return path if path.is_absolute() else _ROOT / path


def load_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Load CSV headers and rows while preserving quoted multi-line fields."""
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]
    return fieldnames, rows


def save_csv_atomic(
    path: Path, fieldnames: list[str], rows: list[dict[str, str]]
) -> None:
    """Write all CSV rows via a temp file and atomic replace."""
    tmp_path = path.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(path)


def ensure_backup(csv_path: Path) -> Path:
    """Copy original sample CSV once if the .original.csv backup does not exist."""
    backup_path = csv_path.with_name(f"{csv_path.stem}.original.csv")
    if not backup_path.exists():
        shutil.copyfile(csv_path, backup_path)
    return backup_path


def format_answer(text: str, show_full: bool) -> str:
    """Truncate long answers to 1500 chars unless show_full is True."""
    if show_full or len(text) <= MAX_DISPLAY_CHARS:
        return text
    return f"{text[:MAX_DISPLAY_CHARS]}\n[truncated, press f to see full]"


def _render_pair(
    row: dict[str, str],
    index: int,
    total: int,
    labelled: int,
    show_full: bool,
    output_fn: Callable[[str], None],
) -> None:
    output_fn(f"\nPair {index + 1} of {total} ({labelled} labelled)")
    output_fn(f"Kind: {row.get('kind', '')}")
    output_fn(f"Prompt:\n{row.get('prompt', '')}")
    output_fn(f"\nAnswer A:\n{format_answer(row.get('answer_a', ''), show_full)}")
    output_fn(f"\nAnswer B:\n{format_answer(row.get('answer_b', ''), show_full)}")


def _count_labelled(rows: list[dict[str, str]]) -> int:
    return sum(1 for row in rows if str(row.get("human_verdict") or "").strip())


def label_session(
    csv_path: Path,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> tuple[int, int]:
    """Run the interactive blind labeling loop and return (labelled, remaining)."""
    ensure_backup(csv_path)
    fieldnames, rows = load_csv(csv_path)
    total = len(rows)
    history: list[int] = []
    pos = 0
    show_full = False

    while pos < total:
        row = rows[pos]
        if str(row.get("human_verdict") or "").strip():
            pos += 1
            show_full = False
            continue

        labelled = _count_labelled(rows)
        _render_pair(row, pos, total, labelled, show_full, output_fn)
        choice = (
            input_fn("\nChoice [a/b/t=tie/f=full/s=skip/u=undo/q=quit]: ")
            .strip()
            .lower()
        )

        if choice in {"a", "b", "t"}:
            row["human_verdict"] = "tie" if choice == "t" else choice
            save_csv_atomic(csv_path, fieldnames, rows)
            history.append(pos)
            pos += 1
            show_full = False
        elif choice == "f":
            show_full = True
        elif choice == "s":
            pos += 1
            show_full = False
        elif choice == "u":
            if not history:
                output_fn("Nothing to undo.")
                continue
            prev_idx = history.pop()
            rows[prev_idx]["human_verdict"] = ""
            save_csv_atomic(csv_path, fieldnames, rows)
            pos = prev_idx
            show_full = False
        elif choice == "q":
            break
        else:
            output_fn("Invalid input. Use a, b, t, f, s, u, or q.")

    labelled = _count_labelled(rows)
    remaining = total - labelled
    output_fn(f"\nSaved. {labelled} labelled, {remaining} remaining.")
    return labelled, remaining


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactively label blind human_sample.csv pairs."
    )
    parser.add_argument("--judge-out", type=str, default="judge_e2e")
    return parser.parse_args()


def main() -> None:
    """Configure UTF-8 console and launch the interactive labeling session."""
    configure_utf8_console()
    args = _parse_args()
    results_dir = load_results_dir(_ROOT / "configs" / "settings.yaml")
    csv_path = results_dir / f"{args.judge_out}.human_sample.csv"
    if not csv_path.exists():
        raise SystemExit(f"Human sample file not found: {csv_path}")
    label_session(csv_path)


if __name__ == "__main__":
    main()
