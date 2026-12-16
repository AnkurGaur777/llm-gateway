import csv
from pathlib import Path

from eval.label_pairs import MAX_DISPLAY_CHARS, label_session, load_csv


def _write_sample_csv(path: Path) -> list[dict[str, str]]:
    fieldnames = [
        "request_id",
        "kind",
        "prompt",
        "answer_a",
        "answer_b",
        "human_verdict",
    ]
    rows = [
        {
            "request_id": "r1",
            "kind": "faq",
            "prompt": "Where is my card?",
            "answer_a": "Line one\nLine two, with comma",
            "answer_b": "Check the app.\n" + ("x" * (MAX_DISPLAY_CHARS + 50)),
            "human_verdict": "",
        },
        {
            "request_id": "r2",
            "kind": "medium",
            "prompt": "Explain inflation briefly.",
            "answer_a": "Prices rise over time.",
            "answer_b": "Purchasing power falls.",
            "human_verdict": "",
        },
        {
            "request_id": "r3",
            "kind": "faq",
            "prompt": "How do I freeze my card?",
            "answer_a": "Tap freeze in card settings.",
            "answer_b": "Open the app and lock it.",
            "human_verdict": "",
        },
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def test_label_pairs_save_undo_skip_full_and_resume(tmp_path: Path) -> None:
    """Verify backup, multiline CSV preservation, undo, skip, full view, and resume."""
    csv_path = tmp_path / "judge_e2e.human_sample.csv"
    original_rows = _write_sample_csv(csv_path)

    outputs: list[str] = []
    # r1: invalid 'x', 'f' (show full), 'a'; r2: 'u' (undo r1), then 'b' on r1;
    # r2: 's' (skip); r3: 't' (tie)
    inputs = iter(["x", "f", "a", "u", "b", "s", "t"])
    labelled, remaining = label_session(
        csv_path,
        input_fn=lambda _prompt: next(inputs),
        output_fn=outputs.append,
    )

    assert (labelled, remaining) == (2, 1)
    assert any("truncated, press f to see full" in msg for msg in outputs)
    assert any("x" * (MAX_DISPLAY_CHARS + 50) in msg for msg in outputs)

    backup_path = tmp_path / "judge_e2e.human_sample.original.csv"
    assert backup_path.exists()
    _, backup_rows = load_csv(backup_path)
    assert [r["human_verdict"] for r in backup_rows] == ["", "", ""]

    fields, saved_rows = load_csv(csv_path)
    assert fields == [
        "request_id",
        "kind",
        "prompt",
        "answer_a",
        "answer_b",
        "human_verdict",
    ]
    assert [r["request_id"] for r in saved_rows] == ["r1", "r2", "r3"]
    assert saved_rows[0]["answer_a"] == original_rows[0]["answer_a"]
    assert [r["human_verdict"] for r in saved_rows] == ["b", "", "tie"]

    # Resume: should skip r1 and r3, prompt only r2, and mark it 'a'.
    resume_outputs: list[str] = []
    resume_inputs = iter(["a"])
    labelled_2, remaining_2 = label_session(
        csv_path,
        input_fn=lambda _prompt: next(resume_inputs),
        output_fn=resume_outputs.append,
    )

    assert (labelled_2, remaining_2) == (3, 0)
    assert any("Pair 2 of 3 (2 labelled)" in msg for msg in resume_outputs)
    _, final_rows = load_csv(csv_path)
    assert [r["human_verdict"] for r in final_rows] == ["b", "a", "tie"]
