from collections import Counter
from pathlib import Path

import pytest

from eval.make_sample import save_sample, stratified_sample


def _fake_workload() -> list[dict]:
    records = []
    kinds = ["faq"] * 60 + ["medium"] * 25 + ["hard"] * 15
    for idx, kind in enumerate(kinds):
        records.append(
            {
                "request_id": f"default-{idx:04d}",
                "kind": kind,
                "prompt": f"prompt {idx}",
                "reference": f"ref {idx}",
                "intent": "intent_0" if kind == "faq" else None,
                "repeat_type": "fresh" if kind == "faq" else None,
                "source_dataset": "fake",
                "source_index": idx,
            }
        )
    return records


def test_stratified_sample_is_deterministic_and_ordered() -> None:
    """Verify fixed seed gives identical samples in original request order."""
    records = _fake_workload()
    sample_a = stratified_sample(records, sample_size=20, seed=42)
    sample_b = stratified_sample(records, sample_size=20, seed=42)

    assert sample_a == sample_b
    assert len(sample_a) == 20
    indices = [row["source_index"] for row in sample_a]
    assert indices == sorted(indices)


def test_stratified_sample_preserves_mix_proportions() -> None:
    """Verify sampled kind counts match the source mix proportions."""
    records = _fake_workload()
    sampled = stratified_sample(records, sample_size=40, seed=7)
    counts = Counter(row["kind"] for row in sampled)

    assert counts["faq"] / 40 == pytest.approx(0.60, abs=0.03)
    assert counts["medium"] / 40 == pytest.approx(0.25, abs=0.03)
    assert counts["hard"] / 40 == pytest.approx(0.15, abs=0.03)


def test_save_sample_writes_jsonl_and_summary(tmp_path: Path) -> None:
    """Verify sample JSONL and summary JSON filenames and contents."""
    source = tmp_path / "default.jsonl"
    sampled = stratified_sample(_fake_workload(), sample_size=10, seed=42)
    sample_path, summary_path = save_sample(sampled, source, sample_size=10, seed=42)

    assert sample_path.name == "default.sample10.jsonl"
    assert summary_path.name == "default.sample10.summary.json"
    assert sample_path.exists()
    assert summary_path.exists()
