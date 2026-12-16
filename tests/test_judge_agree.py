import csv
import json
from pathlib import Path

import pytest

from eval.judge_agree import compute_agreement, evaluate_human_agreement


def test_compute_agreement_hand_verified() -> None:
    """Verify raw agreement, non-tie agreement, confusion table, and Cohen's kappa."""
    human = ["candidate", "candidate", "reference", "tie", "candidate", "tie"]
    judge = ["candidate", "candidate", "reference", "tie", "reference", "candidate"]

    stats = compute_agreement(human, judge)
    assert stats["labelled_rows"] == 6
    assert stats["non_tie_rows"] == 4
    assert stats["raw_agreement"] == pytest.approx(4 / 6)
    assert stats["agreement_excluding_ties"] == pytest.approx(3 / 4)
    assert stats["cohens_kappa"] == pytest.approx(11 / 23)
    assert stats["confusion"]["candidate"]["candidate"] == 2
    assert stats["confusion"]["candidate"]["reference"] == 1
    assert stats["confusion"]["tie"]["candidate"] == 1


def test_evaluate_human_agreement_maps_blind_key_and_skips_blanks(
    tmp_path: Path,
) -> None:
    """Verify CSV label mapping through human_key.json and blank-row skipping."""
    judge_json = tmp_path / "run.json"
    key_json = tmp_path / "run.human_key.json"
    labels_csv = tmp_path / "labels.csv"

    judge_json.write_text(
        json.dumps(
            {
                "pairs": [
                    {"request_id": "r1", "combined_verdict": "candidate_win"},
                    {"request_id": "r2", "combined_verdict": "reference_win"},
                    {"request_id": "r3", "combined_verdict": "tie"},
                ]
            }
        ),
        encoding="utf-8",
    )
    key_json.write_text(
        json.dumps(
            {
                "r1": {"a": "candidate", "b": "reference"},
                "r2": {"a": "candidate", "b": "reference"},
                "r3": {"a": "reference", "b": "candidate"},
            }
        ),
        encoding="utf-8",
    )
    with labels_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["request_id", "kind", "prompt", "answer_a", "answer_b", "human_verdict"]
        )
        writer.writeheader()
        writer.writerow({"request_id": "r1", "kind": "faq", "prompt": "p1", "answer_a": "x", "answer_b": "y", "human_verdict": "a"})
        writer.writerow({"request_id": "r2", "kind": "faq", "prompt": "p2", "answer_a": "x", "answer_b": "y", "human_verdict": "b"})
        writer.writerow({"request_id": "r3", "kind": "medium", "prompt": "p3", "answer_a": "x", "answer_b": "y", "human_verdict": ""})

    stats = evaluate_human_agreement(judge_json, key_json, labels_csv)
    assert stats["labelled_rows"] == 2
    assert stats["raw_agreement"] == 1.0
    assert stats["cohens_kappa"] == 1.0
