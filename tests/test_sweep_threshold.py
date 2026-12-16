import numpy as np
import pytest

from eval.sweep_threshold import (
    build_thresholds,
    compute_metrics,
    compute_similarities,
    pick_recommended_threshold,
    sweep_thresholds,
)


def test_compute_metrics_hand_verified() -> None:
    """Verify hit_rate, false_hit_rate, precision, and f1 on a small example."""
    similarities = [0.92, 0.84, 0.72, 0.86, 0.68, 0.55]
    labels = [True, True, True, False, False, False]

    at_80 = compute_metrics(similarities, labels, threshold=0.80)
    assert at_80["hit_rate"] == pytest.approx(2 / 3)
    assert at_80["false_hit_rate"] == pytest.approx(1 / 3)
    assert at_80["precision"] == pytest.approx(2 / 3)
    assert at_80["f1"] == pytest.approx(2 / 3)

    at_85 = compute_metrics(similarities, labels, threshold=0.85)
    assert at_85["hit_rate"] == pytest.approx(1 / 3)
    assert at_85["false_hit_rate"] == pytest.approx(1 / 3)
    assert at_85["precision"] == pytest.approx(0.5)
    assert at_85["f1"] == pytest.approx(0.4)

    at_90 = compute_metrics(similarities, labels, threshold=0.90)
    assert at_90["hit_rate"] == pytest.approx(1 / 3)
    assert at_90["false_hit_rate"] == pytest.approx(0.0)
    assert at_90["precision"] == pytest.approx(1.0)
    assert at_90["f1"] == pytest.approx(0.5)

    at_95 = compute_metrics(similarities, labels, threshold=0.95)
    assert at_95["hit_rate"] == 0.0
    assert at_95["false_hit_rate"] == 0.0
    assert at_95["precision"] == 0.0
    assert at_95["f1"] == 0.0


def test_pick_recommended_threshold() -> None:
    """Verify lowest threshold meeting false_hit_rate target is selected."""
    similarities = [0.92, 0.84, 0.72, 0.86, 0.68, 0.55]
    labels = [True, True, True, False, False, False]
    rows = sweep_thresholds(similarities, labels, [0.80, 0.85, 0.90, 0.95])

    rec = pick_recommended_threshold(rows, target_false_hit_rate=0.01)
    assert rec is not None
    assert rec["threshold"] == 0.90
    assert rec["hit_rate"] == pytest.approx(1 / 3)

    assert pick_recommended_threshold(rows[:2], target_false_hit_rate=0.01) is None


def test_compute_similarities_unit_vectors() -> None:
    """Verify cosine similarity dot product on normalized vectors."""
    embeddings = {
        "a": np.array([1.0, 0.0]),
        "b": np.array([0.6, 0.8]),
        "c": np.array([0.0, 1.0]),
    }
    pairs = [
        {"query_a": "a", "query_b": "b"},
        {"query_a": "a", "query_b": "c"},
    ]
    sims = compute_similarities(pairs, embeddings)
    assert sims == pytest.approx([0.6, 0.0])


def test_build_thresholds_range() -> None:
    """Verify inclusive rounded threshold generation without float drift."""
    thresholds = build_thresholds(0.50, 0.99, 0.01)
    assert len(thresholds) == 50
    assert thresholds[0] == 0.50
    assert thresholds[-1] == 0.99
