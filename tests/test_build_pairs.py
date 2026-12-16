import csv
from pathlib import Path

from eval.build_pairs import (
    FIELDNAMES,
    build_pairs,
    filter_clusters,
    load_config,
    save_pairs,
)


def _sample_data() -> tuple[dict[str, list[str]], list[list[str]]]:
    by_intent = {
        "activate_my_card": [
            "How do I activate my new card?",
            "Please activate my card now.",
            "Where can I turn on my card?",
            "My card arrived, how do I enable it?",
        ],
        "card_arrival": [
            "When will my card arrive?",
            "I am still waiting on my card.",
            "How long does card delivery take?",
            "Has my physical card been shipped?",
        ],
        "lost_or_stolen_card": [
            "I lost my card today.",
            "Someone stole my debit card.",
            "My card is missing, please freeze it.",
            "Can you block my stolen card?",
        ],
    }
    clusters = [["activate_my_card", "card_arrival", "lost_or_stolen_card"]]
    return by_intent, clusters


def test_build_pairs_is_balanced_and_deterministic() -> None:
    """Verify balanced counts, hard negative constraints, and seed determinism."""
    by_intent, clusters = _sample_data()
    pairs_a = build_pairs(by_intent, clusters, total=10, seed=42)
    pairs_b = build_pairs(by_intent, clusters, total=10, seed=42)

    assert pairs_a == pairs_b
    assert len(pairs_a) == 10
    positives = [p for p in pairs_a if p["is_paraphrase"]]
    negatives = [p for p in pairs_a if not p["is_paraphrase"]]
    assert len(positives) == 5
    assert len(negatives) == 5
    assert all(p["intent_a"] == p["intent_b"] and p["query_a"] != p["query_b"] for p in positives)
    assert all(p["intent_a"] != p["intent_b"] for p in negatives)


def test_filter_clusters_drops_missing_intents() -> None:
    """Verify cluster filtering retains only valid multi-intent groups."""
    raw = {"a": ["x", "y", "z"], "b": ["x", "missing"]}
    assert filter_clusters(raw, {"x", "y"}) == [["x", "y"]]


def test_save_pairs_writes_expected_csv(tmp_path: Path) -> None:
    """Verify CSV output headers and row serialization."""
    by_intent, clusters = _sample_data()
    pairs = build_pairs(by_intent, clusters, total=6, seed=7)
    out = tmp_path / "pairs.csv"
    save_pairs(pairs, out)

    with out.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    assert list(rows[0].keys()) == FIELDNAMES
    assert len(rows) == 6


def test_load_config_reads_settings() -> None:
    """Verify project settings.yaml loads expected keys."""
    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "configs" / "settings.yaml")
    assert cfg["seed"] == 42
    assert cfg["pairs"]["total"] == 2000
