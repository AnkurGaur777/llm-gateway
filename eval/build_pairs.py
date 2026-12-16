import csv
import random
from pathlib import Path
from typing import Any

import yaml
from datasets import load_dataset

PairRow = dict[str, str | bool]
FIELDNAMES = ["query_a", "query_b", "intent_a", "intent_b", "is_paraphrase"]


def load_config(path: Path) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_queries(dataset_name: str, splits: list[str]) -> dict[str, list[str]]:
    """Load Banking77 queries grouped by intent label across splits."""
    dataset = load_dataset(dataset_name)
    label_names: list[str] = dataset[splits[0]].features["label"].names
    grouped: dict[str, set[str]] = {name: set() for name in label_names}

    for split in splits:
        for row in dataset[split]:
            intent = label_names[int(row["label"])]
            text = str(row["text"]).strip()
            if text:
                grouped[intent].add(text)

    # Sort per-intent queries so sampling depends solely on the PRNG seed.
    return {intent: sorted(texts) for intent, texts in grouped.items() if texts}


def filter_clusters(
    clusters: dict[str, list[str]], valid_intents: set[str]
) -> list[list[str]]:
    """Filter configured intent clusters to intents present in the dataset."""
    filtered: list[list[str]] = []
    for intents in clusters.values():
        present = [intent for intent in intents if intent in valid_intents]
        if len(present) >= 2:
            filtered.append(present)
    return filtered


def _canonical_pair(query_a: str, query_b: str) -> tuple[str, str]:
    return (query_a, query_b) if query_a <= query_b else (query_b, query_a)


def sample_positives(
    by_intent: dict[str, list[str]], count: int, rng: random.Random
) -> list[PairRow]:
    """Sample positive query pairs sharing an intent with distinct text."""
    intents = sorted(k for k, v in by_intent.items() if len(v) >= 2)
    if not intents or count <= 0:
        return []

    pairs: list[PairRow] = []
    seen: set[tuple[str, str]] = set()
    max_attempts = count * 50

    for _ in range(max_attempts):
        if len(pairs) >= count:
            break
        intent = rng.choice(intents)
        query_a, query_b = rng.sample(by_intent[intent], 2)
        key = _canonical_pair(query_a, query_b)
        if query_a == query_b or key in seen:
            continue
        seen.add(key)
        pairs.append(
            {
                "query_a": query_a,
                "query_b": query_b,
                "intent_a": intent,
                "intent_b": intent,
                "is_paraphrase": True,
            }
        )

    return pairs


def sample_hard_negatives(
    by_intent: dict[str, list[str]],
    clusters: list[list[str]],
    count: int,
    rng: random.Random,
) -> list[PairRow]:
    """Sample hard negative pairs from different intents within related clusters."""
    eligible = [
        [intent for intent in cluster if by_intent.get(intent)]
        for cluster in clusters
    ]
    eligible = [cluster for cluster in eligible if len(cluster) >= 2]
    if not eligible or count <= 0:
        return []

    pairs: list[PairRow] = []
    seen: set[tuple[str, str]] = set()
    max_attempts = count * 50

    for _ in range(max_attempts):
        if len(pairs) >= count:
            break
        cluster = rng.choice(eligible)
        intent_a, intent_b = rng.sample(cluster, 2)
        query_a = rng.choice(by_intent[intent_a])
        query_b = rng.choice(by_intent[intent_b])
        key = _canonical_pair(query_a, query_b)
        if query_a == query_b or key in seen:
            continue
        seen.add(key)
        pairs.append(
            {
                "query_a": query_a,
                "query_b": query_b,
                "intent_a": intent_a,
                "intent_b": intent_b,
                "is_paraphrase": False,
            }
        )

    return pairs


def build_pairs(
    by_intent: dict[str, list[str]],
    clusters: list[list[str]],
    total: int,
    seed: int,
) -> list[PairRow]:
    """Build a balanced, shuffled list of positive and hard negative query pairs."""
    rng = random.Random(seed)
    half = total // 2
    positives = sample_positives(by_intent, half, rng)
    negatives = sample_hard_negatives(by_intent, clusters, total - len(positives), rng)
    pairs = positives + negatives
    rng.shuffle(pairs)
    return pairs


def save_pairs(pairs: list[PairRow], output_path: Path) -> None:
    """Write labelled query pairs to a CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(pairs)


def print_summary(pairs: list[PairRow], sample_size: int) -> None:
    """Print pair counts and sample rows for positive and negative classes."""
    positives = [row for row in pairs if row["is_paraphrase"]]
    negatives = [row for row in pairs if not row["is_paraphrase"]]

    print(f"Total pairs: {len(pairs)}")
    print(f"Positive pairs (is_paraphrase=True): {len(positives)}")
    print(f"Hard negative pairs (is_paraphrase=False): {len(negatives)}")

    print("\nSample positive pairs:")
    for row in positives[:sample_size]:
        print(
            f"  [{row['intent_a']}] {row['query_a']!r} <-> {row['query_b']!r}"
        )

    print("\nSample hard negative pairs:")
    for row in negatives[:sample_size]:
        print(
            f"  [{row['intent_a']} vs {row['intent_b']}] "
            f"{row['query_a']!r} <-> {row['query_b']!r}"
        )


def main() -> None:
    """Run the Banking77 pair-generation pipeline from configuration."""
    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "configs" / "settings.yaml")

    by_intent = load_queries(cfg["dataset"]["name"], cfg["dataset"]["splits"])
    clusters = filter_clusters(
        cfg["hard_negative_clusters"], set(by_intent.keys())
    )
    pairs = build_pairs(
        by_intent=by_intent,
        clusters=clusters,
        total=int(cfg["pairs"]["total"]),
        seed=int(cfg["seed"]),
    )

    output_path = root / cfg["pairs"]["output_path"]
    save_pairs(pairs, output_path)
    print_summary(pairs, int(cfg["pairs"]["sample_rows"]))


if __name__ == "__main__":
    main()
