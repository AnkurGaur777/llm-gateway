import csv
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sentence_transformers import SentenceTransformer

SUMMARY_THRESHOLDS = [0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
CSV_FIELDS = ["threshold", "hit_rate", "false_hit_rate", "precision", "f1"]


def load_config(path: Path) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_pairs(path: Path) -> list[dict[str, Any]]:
    """Load labelled query pairs from a CSV file."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for raw in csv.DictReader(fh):
            rows.append(
                {
                    "query_a": raw["query_a"],
                    "query_b": raw["query_b"],
                    "is_paraphrase": raw["is_paraphrase"].strip().lower()
                    in {"true", "1", "yes"},
                }
            )
    return rows


def embed_queries(
    queries: list[str], model_name: str
) -> dict[str, np.ndarray]:
    """Embed unique queries once with L2-normalized sentence embeddings."""
    unique = sorted(set(queries))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)
    vectors = model.encode(
        unique,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return {query: vectors[idx] for idx, query in enumerate(unique)}


def compute_similarities(
    pairs: list[dict[str, Any]], embeddings: dict[str, np.ndarray]
) -> list[float]:
    """Compute cosine similarities for pairs using normalized embeddings."""
    return [
        float(np.dot(embeddings[row["query_a"]], embeddings[row["query_b"]]))
        for row in pairs
    ]


def build_thresholds(t_min: float, t_max: float, step: float) -> list[float]:
    """Generate rounded threshold values across the inclusive sweep range."""
    count = int(round((t_max - t_min) / step))
    values = [round(t_min + idx * step, 4) for idx in range(count + 1)]
    return [val for val in values if val <= t_max + 1e-9]


def compute_metrics(
    similarities: list[float], labels: list[bool], threshold: float
) -> dict[str, float]:
    """Compute hit_rate, false_hit_rate, precision, and f1 at one threshold."""
    tp = sum(
        1 for sim, is_pos in zip(similarities, labels) if is_pos and sim >= threshold
    )
    fp = sum(
        1 for sim, is_pos in zip(similarities, labels) if not is_pos and sim >= threshold
    )
    total_pos = sum(1 for is_pos in labels if is_pos)
    total_neg = len(labels) - total_pos

    hit_rate = tp / total_pos if total_pos else 0.0
    false_hit_rate = fp / total_neg if total_neg else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (
        2.0 * precision * hit_rate / (precision + hit_rate)
        if (precision + hit_rate)
        else 0.0
    )
    return {
        "threshold": threshold,
        "hit_rate": hit_rate,
        "false_hit_rate": false_hit_rate,
        "precision": precision,
        "f1": f1,
    }


def sweep_thresholds(
    similarities: list[float], labels: list[bool], thresholds: list[float]
) -> list[dict[str, float]]:
    """Evaluate cache metrics across all candidate thresholds."""
    return [compute_metrics(similarities, labels, t) for t in thresholds]


def pick_recommended_threshold(
    rows: list[dict[str, float]], target_false_hit_rate: float
) -> dict[str, float] | None:
    """Return the lowest threshold meeting the target false-hit-rate ceiling."""
    candidates = [
        row for row in rows if row["false_hit_rate"] <= target_false_hit_rate
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda row: row["threshold"])


def save_sweep_csv(rows: list[dict[str, float]], output_path: Path) -> None:
    """Write threshold sweep metrics to a CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "threshold": f"{row['threshold']:.2f}",
                    "hit_rate": f"{row['hit_rate']:.6f}",
                    "false_hit_rate": f"{row['false_hit_rate']:.6f}",
                    "precision": f"{row['precision']:.6f}",
                    "f1": f"{row['f1']:.6f}",
                }
            )


def save_curve_plot(
    rows: list[dict[str, float]],
    recommended: dict[str, float] | None,
    output_path: Path,
) -> None:
    """Plot hit_rate and false_hit_rate versus threshold and mark recommendation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    thresholds = [row["threshold"] for row in rows]
    hit_rates = [row["hit_rate"] for row in rows]
    false_hit_rates = [row["false_hit_rate"] for row in rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, hit_rates, label="Hit Rate (Paraphrases)", linewidth=2)
    ax.plot(
        thresholds,
        false_hit_rates,
        label="False Hit Rate (Hard Negatives)",
        linewidth=2,
    )

    if recommended is not None:
        rec_t = recommended["threshold"]
        ax.axvline(
            rec_t,
            color="black",
            linestyle="--",
            linewidth=1.5,
            label=f"Recommended ({rec_t:.2f}, hit={recommended['hit_rate']:.2%})",
        )
        ax.scatter([rec_t], [recommended["hit_rate"]], color="black", zorder=5)

    ax.set_title("Semantic Cache Similarity Threshold Sweep")
    ax.set_xlabel("Cosine Similarity Threshold")
    ax.set_ylabel("Rate")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def print_summary(
    rows: list[dict[str, float]],
    recommended: dict[str, float] | None,
    target_false_hit_rate: float,
) -> None:
    """Print the recommended threshold and a summary table at key thresholds."""
    if recommended is not None:
        print(
            f"Recommended threshold (false_hit_rate <= {target_false_hit_rate:.2f}): "
            f"{recommended['threshold']:.2f} | hit_rate={recommended['hit_rate']:.4f} "
            f"| false_hit_rate={recommended['false_hit_rate']:.4f}"
        )
    else:
        print(
            f"No threshold met false_hit_rate <= {target_false_hit_rate:.2f}."
        )

    print("\nThreshold  Hit Rate  False Hit Rate  Precision      F1")
    for target in SUMMARY_THRESHOLDS:
        match = next(
            (r for r in rows if abs(r["threshold"] - target) < 1e-6), None
        )
        if match is None:
            continue
        print(
            f"{match['threshold']:9.2f}  {match['hit_rate']:8.4f}  "
            f"{match['false_hit_rate']:14.4f}  {match['precision']:9.4f}  "
            f"{match['f1']:6.4f}"
        )


def main() -> None:
    """Run the semantic-cache similarity-threshold sweep from configuration."""
    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "configs" / "settings.yaml")
    sweep_cfg = cfg["sweep"]

    pairs = load_pairs(root / cfg["pairs"]["output_path"])
    all_queries = [q for row in pairs for q in (row["query_a"], row["query_b"])]
    embeddings = embed_queries(all_queries, sweep_cfg["embedding_model"])
    similarities = compute_similarities(pairs, embeddings)
    labels = [bool(row["is_paraphrase"]) for row in pairs]

    thresholds = build_thresholds(
        float(sweep_cfg["threshold_min"]),
        float(sweep_cfg["threshold_max"]),
        float(sweep_cfg["threshold_step"]),
    )
    rows = sweep_thresholds(similarities, labels, thresholds)
    target_fhr = float(sweep_cfg["target_false_hit_rate"])
    recommended = pick_recommended_threshold(rows, target_fhr)

    results_dir = root / sweep_cfg["results_dir"]
    save_sweep_csv(rows, results_dir / "threshold_sweep.csv")
    save_curve_plot(rows, recommended, results_dir / "threshold_curve.png")
    print_summary(rows, recommended, target_fhr)


if __name__ == "__main__":
    main()
