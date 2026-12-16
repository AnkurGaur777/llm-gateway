import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.score import score_hard_row
from gateway.cache.semantic import Embedder, SentenceTransformerEmbedder
from gateway.router import (
    AlwaysHostedRouter,
    AlwaysLocalRouter,
    EmbeddingRouter,
    RouteTarget,
    RuleRouter,
)

ORACLE_POLICY_NAME = "oracle (unreachable upper bound)"
TARGET_NOTE = "Target (kind == 'hard') is a proxy for difficulty."

_CSV_FIELDS = [
    "policy",
    "requests",
    "hosted_share",
    "faq_hosted_share",
    "medium_hosted_share",
    "hard_hosted_share",
    "hard_accuracy",
    "completion_rate",
    "cost_per_1k_requests_usd",
    "wasted_faq_hosted",
    "wasted_medium_hosted",
    "wasted_hosted_total",
    "target_precision",
    "target_recall",
]


class _MemoizedEmbedder:
    def __init__(self, inner: Embedder) -> None:
        self.inner = inner
        self._cache: dict[str, np.ndarray] = {}

    def embed(self, text: str) -> np.ndarray:
        vec = self._cache.get(text)
        if vec is None:
            vec = self.inner.embed(text)
            self._cache[text] = vec
        return vec


def load_yaml(path: Path) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load records from a JSONL file."""
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _index_latest(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        latest[str(row["request_id"])] = row
    return latest


def join_ok_requests(
    workload_rows: list[dict[str, Any]],
    local_rows: list[dict[str, Any]],
    hosted_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Join workload with both runs keeping only requests with status ok in both."""
    local_by_id = _index_latest(local_rows)
    hosted_by_id = _index_latest(hosted_rows)

    joined: list[dict[str, Any]] = []
    for w_row in workload_rows:
        req_id = str(w_row["request_id"])
        local = local_by_id.get(req_id)
        hosted = hosted_by_id.get(req_id)
        if (
            local is not None
            and hosted is not None
            and local.get("status") == "ok"
            and hosted.get("status") == "ok"
        ):
            joined.append(
                {
                    "request_id": req_id,
                    "kind": str(w_row["kind"]),
                    "prompt": str(w_row["prompt"]),
                    "reference": w_row.get("reference"),
                    "local": local,
                    "hosted": hosted,
                }
            )

    excluded = len(workload_rows) - len(joined)
    return joined, excluded


def oracle_decisions(
    joined: list[dict[str, Any]], tolerance: float = 1e-6
) -> list[RouteTarget]:
    """Send hard requests to hosted only when local failed, and all else to local."""
    decisions: list[RouteTarget] = []
    for item in joined:
        if item["kind"] != "hard":
            decisions.append("local")
            continue
        label, _ = score_hard_row(
            item["local"], str(item["reference"]), tolerance
        )
        decisions.append("local" if label == "correct" else "hosted")
    return decisions


def cross_validate_embedding_router(
    joined: list[dict[str, Any]],
    embedding_model: str,
    n_splits: int = 5,
    seed: int = 42,
    embedder: Embedder | None = None,
    on_fold: Callable[[list[int], list[int]], None] | None = None,
) -> list[RouteTarget]:
    """Generate out-of-fold EmbeddingRouter decisions using stratified k-fold CV."""
    prompts = [item["prompt"] for item in joined]
    kinds = [item["kind"] for item in joined]
    targets = [item["kind"] == "hard" for item in joined]

    shared_embedder: Embedder = embedder or _MemoizedEmbedder(
        SentenceTransformerEmbedder(embedding_model)
    )

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    decisions: list[RouteTarget] = ["local"] * len(joined)

    for train_idx, test_idx in splitter.split(prompts, kinds):
        train_list = train_idx.tolist()
        test_list = test_idx.tolist()
        if on_fold is not None:
            on_fold(train_list, test_list)

        router = EmbeddingRouter(
            embedding_model=embedding_model,
            embedder=shared_embedder,
            random_state=seed,
        )
        router.fit([(prompts[idx], targets[idx]) for idx in train_list])
        for idx in test_list:
            route_target, _ = router.route(prompts[idx])
            decisions[idx] = route_target

    return decisions


def compute_precision_recall(
    targets: list[bool], decisions: list[RouteTarget]
) -> tuple[float, float]:
    """Compute precision and recall of hosted predictions against target booleans."""
    tp = sum(1 for t, d in zip(targets, decisions) if t and d == "hosted")
    fp = sum(1 for t, d in zip(targets, decisions) if not t and d == "hosted")
    fn = sum(1 for t, d in zip(targets, decisions) if t and d != "hosted")
    precision = round(tp / (tp + fp), 6) if (tp + fp) else 0.0
    recall = round(tp / (tp + fn), 6) if (tp + fn) else 0.0
    return precision, recall


def evaluate_policy(
    policy_name: str,
    joined: list[dict[str, Any]],
    decisions: list[RouteTarget],
    tolerance: float = 1e-6,
    target_precision: float | None = None,
    target_recall: float | None = None,
) -> dict[str, Any]:
    """Compute routing, hard accuracy, completion, cost, and wasted-spend metrics."""
    total = len(joined)
    kind_totals: Counter[str] = Counter(item["kind"] for item in joined)
    hosted_by_kind: Counter[str] = Counter()

    hard_total = 0
    hard_correct = 0
    ok_count = 0
    total_cost = 0.0

    for item, target in zip(joined, decisions):
        kind = item["kind"]
        if target == "hosted":
            hosted_by_kind[kind] += 1
            chosen = item["hosted"]
        else:
            chosen = item["local"]

        if chosen.get("status") == "ok":
            ok_count += 1
        total_cost += float(chosen.get("cost_usd", 0.0))

        if kind == "hard":
            hard_total += 1
            label, _ = score_hard_row(chosen, str(item["reference"]), tolerance)
            if label == "correct":
                hard_correct += 1

    hosted_total = sum(hosted_by_kind.values())
    wasted_faq = hosted_by_kind["faq"]
    wasted_medium = hosted_by_kind["medium"]

    return {
        "policy": policy_name,
        "requests": total,
        "hosted_share": round(hosted_total / total, 6) if total else 0.0,
        "faq_hosted_share": (
            round(wasted_faq / kind_totals["faq"], 6) if kind_totals["faq"] else 0.0
        ),
        "medium_hosted_share": (
            round(wasted_medium / kind_totals["medium"], 6)
            if kind_totals["medium"]
            else 0.0
        ),
        "hard_hosted_share": (
            round(hosted_by_kind["hard"] / kind_totals["hard"], 6)
            if kind_totals["hard"]
            else 0.0
        ),
        "hard_accuracy": (
            round(hard_correct / hard_total, 6) if hard_total else 0.0
        ),
        "completion_rate": round(ok_count / total, 6) if total else 0.0,
        "cost_per_1k_requests_usd": (
            round((total_cost / total) * 1000.0, 6) if total else 0.0
        ),
        "wasted_faq_hosted": wasted_faq,
        "wasted_medium_hosted": wasted_medium,
        "wasted_hosted_total": wasted_faq + wasted_medium,
        "target_precision": target_precision,
        "target_recall": target_recall,
    }


def run_router_simulation(
    workload_rows: list[dict[str, Any]],
    local_rows: list[dict[str, Any]],
    hosted_rows: list[dict[str, Any]],
    cfg: dict[str, Any],
    workload_label: str = "",
    local_run_name: str = "baseline_b_local",
    hosted_run_name: str = "baseline_a_strong",
    embedder: Embedder | None = None,
    save_model_path: Path | None = None,
) -> dict[str, Any]:
    """Run all routing policies and 5-fold CV embedding router on joined ok rows."""
    joined, excluded = join_ok_requests(workload_rows, local_rows, hosted_rows)
    if not joined:
        raise ValueError("No overlapping requests with status 'ok' in both runs")

    seed = int(cfg["seed"])
    tolerance = float(cfg["score"]["numeric_tolerance"])
    router_cfg = cfg["router"]
    embedding_model = str(cfg["sweep"]["embedding_model"])
    cv_folds = int(router_cfg["cv_folds"])

    shared_embedder: Embedder = embedder or _MemoizedEmbedder(
        SentenceTransformerEmbedder(embedding_model)
    )

    rule_router = RuleRouter.from_config(router_cfg)
    always_local = AlwaysLocalRouter()
    always_hosted = AlwaysHostedRouter()

    targets = [item["kind"] == "hard" for item in joined]
    rule_decisions = [rule_router.route(item["prompt"])[0] for item in joined]
    emb_decisions = cross_validate_embedding_router(
        joined=joined,
        embedding_model=embedding_model,
        n_splits=cv_folds,
        seed=seed,
        embedder=shared_embedder,
    )

    if save_model_path is not None:
        full_router = EmbeddingRouter(
            embedding_model=embedding_model,
            embedder=shared_embedder,
            random_state=seed,
        )
        full_router.fit([(item["prompt"], item["kind"] == "hard") for item in joined])
        full_router.save(save_model_path)

    rule_p, rule_r = compute_precision_recall(targets, rule_decisions)
    emb_p, emb_r = compute_precision_recall(targets, emb_decisions)

    policies = [
        evaluate_policy(
            "always_local",
            joined,
            [always_local.route(item["prompt"])[0] for item in joined],
            tolerance,
        ),
        evaluate_policy(
            "always_hosted",
            joined,
            [always_hosted.route(item["prompt"])[0] for item in joined],
            tolerance,
        ),
        evaluate_policy(
            "rule_router",
            joined,
            rule_decisions,
            tolerance,
            target_precision=rule_p,
            target_recall=rule_r,
        ),
        evaluate_policy(
            "embedding_router",
            joined,
            emb_decisions,
            tolerance,
            target_precision=emb_p,
            target_recall=emb_r,
        ),
        evaluate_policy(
            ORACLE_POLICY_NAME,
            joined,
            oracle_decisions(joined, tolerance),
            tolerance,
        ),
    ]

    return {
        "workload": workload_label,
        "local_run": local_run_name,
        "hosted_run": hosted_run_name,
        "total_workload_requests": len(workload_rows),
        "joined_ok_requests": len(joined),
        "excluded_requests": excluded,
        "target_note": TARGET_NOTE,
        "router_target_metrics": {
            "rule_router": {"precision": rule_p, "recall": rule_r},
            "embedding_router": {"precision": emb_p, "recall": emb_r},
        },
        "policies": policies,
    }


def save_outputs(
    report: dict[str, Any], results_dir: Path, out_name: str
) -> tuple[Path, Path, Path]:
    """Write router simulation JSON, CSV, and Pareto PNG plot."""
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"{out_name}.json"
    csv_path = results_dir / f"{out_name}.csv"
    plot_path = results_dir / f"{out_name}.png"

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")

    policies = report["policies"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(policies)

    save_plot(policies, plot_path)
    return json_path, csv_path, plot_path


def save_plot(policies: list[dict[str, Any]], plot_path: Path) -> None:
    """Plot cost per 1000 requests against hard accuracy for each routing policy."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for row in policies:
        x = float(row["cost_per_1k_requests_usd"])
        y = float(row["hard_accuracy"])
        label = str(row["policy"])
        marker = "*" if label == ORACLE_POLICY_NAME else "o"
        size = 150 if label == ORACLE_POLICY_NAME else 80
        ax.scatter([x], [y], s=size, marker=marker, label=label)
        ax.annotate(
            label,
            (x, y),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )

    ax.set_title("Router Cost vs Hard Accuracy")
    ax.set_xlabel("Estimated Cost per 1,000 Requests (USD)")
    ax.set_ylabel("Hard Accuracy")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def print_report(report: dict[str, Any]) -> None:
    """Print exclusion counts, proxy target precision/recall, and policy table."""
    print(
        f"Joined ok requests: {report['joined_ok_requests']}/"
        f"{report['total_workload_requests']} "
        f"(excluded {report['excluded_requests']} missing or non-ok)"
    )
    print(report["target_note"])
    for name, metrics in report["router_target_metrics"].items():
        print(
            f"  {name}: precision={metrics['precision']:.4f}, "
            f"recall={metrics['recall']:.4f}"
        )
    df = pd.DataFrame(report["policies"]).astype(object).fillna("-")
    print()
    print(df.to_string(index=False))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate gateway routing policies offline."
    )
    parser.add_argument(
        "--workload",
        type=Path,
        default=Path("data/workloads/default.sample500.jsonl"),
    )
    parser.add_argument("--local-run", type=str, default="baseline_b_local")
    parser.add_argument("--hosted-run", type=str, default="baseline_a_strong")
    parser.add_argument("--out", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    """Load workload and baseline runs, simulate routing, and save outputs."""
    args = _parse_args()
    cfg = load_yaml(_ROOT / "configs" / "settings.yaml")
    runs_dir = _ROOT / str(cfg["score"]["runs_dir"])
    results_dir = _ROOT / str(cfg["router"]["results_dir"])
    model_path = _ROOT / str(cfg["router"]["model_path"])

    workload_path = (
        args.workload if args.workload.is_absolute() else _ROOT / args.workload
    )
    local_path = runs_dir / f"{args.local_run}.jsonl"
    hosted_path = runs_dir / f"{args.hosted_run}.jsonl"
    for path in (workload_path, local_path, hosted_path):
        if not path.exists():
            raise SystemExit(f"Required input file not found: {path}")

    report = run_router_simulation(
        workload_rows=load_jsonl(workload_path),
        local_rows=load_jsonl(local_path),
        hosted_rows=load_jsonl(hosted_path),
        cfg=cfg,
        workload_label=workload_path.as_posix(),
        local_run_name=args.local_run,
        hosted_run_name=args.hosted_run,
        save_model_path=model_path,
    )
    save_outputs(report, results_dir, args.out)
    print_report(report)


if __name__ == "__main__":
    main()
