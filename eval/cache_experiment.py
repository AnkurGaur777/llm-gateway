import argparse
import csv
import gc
import json
import shutil
import sys
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from gateway.cache.exact import ExactCache
from gateway.cache.semantic import (
    Embedder,
    SemanticCache,
    SentenceTransformerEmbedder,
)
from gateway.pricing import ModelPrice, compute_cost, load_pricing
from gateway.providers.base import ProviderResult
from gateway.schemas import ChatMessage, ChatRequest

_CSV_FIELDS = [
    "mix",
    "config",
    "requests",
    "exact_hits",
    "semantic_hits",
    "misses",
    "hit_rate",
    "faq_hit_rate",
    "medium_hit_rate",
    "hard_hit_rate",
    "false_hits",
    "false_hit_rate",
    "faq_false_hit_rate",
    "hard_false_hit_rate",
    "medium_false_hit_rate",
    "estimated_cost_avoided_usd",
    "cost_per_1k_without_cache_usd",
    "cost_per_1k_with_cache_usd",
]


class MemoizedEmbedder:
    """In-memory memoizing wrapper around an Embedder to avoid duplicate encoding."""

    def __init__(self, inner: Embedder) -> None:
        """Wrap an Embedder and cache vectors by exact prompt string."""
        self.inner = inner
        self._cache: dict[str, np.ndarray] = {}

    def embed(self, text: str) -> np.ndarray:
        """Return cached embedding or compute it once via the wrapped embedder."""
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


def _compute_ok_token_averages(
    rows: list[dict[str, Any]],
) -> dict[str, tuple[float, float]]:
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    if not ok_rows:
        raise ValueError("Baseline run has no rows with status 'ok'")

    overall_prompt = sum(int(r["prompt_tokens"]) for r in ok_rows) / len(ok_rows)
    overall_completion = sum(int(r["completion_tokens"]) for r in ok_rows) / len(ok_rows)

    averages: dict[str, tuple[float, float]] = {}
    for kind in ("faq", "medium", "hard"):
        subset = [row for row in ok_rows if row.get("kind") == kind]
        if subset:
            avg_p = sum(int(r["prompt_tokens"]) for r in subset) / len(subset)
            avg_c = sum(int(r["completion_tokens"]) for r in subset) / len(subset)
            averages[kind] = (avg_p, avg_c)
        else:
            averages[kind] = (overall_prompt, overall_completion)
    return averages


def resolve_token_averages(
    runs_dir: Path,
    primary_name: str,
    fallback_name: str,
) -> tuple[dict[str, tuple[float, float]], str, str | None]:
    """Load ok-row per-kind token averages from primary baseline or fallback run."""
    primary_path = runs_dir / f"{primary_name}.jsonl"
    if primary_path.exists():
        rows = load_jsonl(primary_path)
        return _compute_ok_token_averages(rows), primary_name, None

    fallback_path = runs_dir / f"{fallback_name}.jsonl"
    if fallback_path.exists():
        rows = load_jsonl(fallback_path)
        notice = (
            f"Baseline {primary_path.name} not found; using ok-row token averages "
            f"from {fallback_path.name}."
        )
        return _compute_ok_token_averages(rows), fallback_name, notice

    raise FileNotFoundError(
        f"Neither {primary_path} nor {fallback_path} exists."
    )


def _ground_truth_label(row: dict[str, Any]) -> str | None:
    kind = str(row["kind"])
    if kind == "faq":
        val = row.get("intent") or row.get("reference")
        return str(val) if val is not None else None
    if kind == "hard":
        val = row.get("reference")
        return str(val) if val is not None else None
    return None


def _labels_match(
    kind: str, label_a: str | None, label_b: str | None, tolerance: float = 1e-6
) -> bool:
    if label_a is None or label_b is None:
        return False
    if kind == "hard":
        try:
            num_a = float(label_a.replace(",", "").strip())
            num_b = float(label_b.replace(",", "").strip())
            return abs(num_a - num_b) <= tolerance
        except ValueError:
            return label_a == label_b
    return label_a == label_b


def build_configurations(thresholds: list[float]) -> list[dict[str, Any]]:
    """Build the ordered list of cache configurations to evaluate."""
    configs: list[dict[str, Any]] = [
        {"name": "no_cache", "exact": False, "threshold": None},
        {"name": "exact_only", "exact": True, "threshold": None},
    ]
    for threshold in thresholds:
        configs.append(
            {
                "name": f"exact_plus_semantic_{threshold:.2f}",
                "exact": True,
                "threshold": float(threshold),
            }
        )
    return configs


def replay_configuration(
    mix_name: str,
    config: dict[str, Any],
    workload_rows: list[dict[str, Any]],
    model_name: str,
    embedder: Embedder,
    tmp_dir: Path,
    ttl_s: float,
    max_entries: int,
    token_averages: dict[str, tuple[float, float]],
    pricing: dict[str, ModelPrice],
    priced_model: str,
    examples_limit: int = 10,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Replay one workload through a cache configuration using isolated temp DBs."""
    cfg_name = str(config["name"])
    exact_cache = (
        ExactCache(
            db_path=tmp_dir / "exact.db",
            ttl_s=ttl_s,
            max_entries=max_entries,
        )
        if config["exact"]
        else None
    )
    semantic_cache = (
        SemanticCache(
            db_path=tmp_dir / "semantic.db",
            threshold=float(config["threshold"]),
            ttl_s=ttl_s,
            max_entries=max_entries,
            embedder=embedder,
        )
        if config["threshold"] is not None
        else None
    )

    placeholder = ProviderResult(
        text="stored",
        prompt_tokens=0,
        completion_tokens=0,
        latency_ms=0.0,
        finish_reason="stop",
    )

    exact_hits = 0
    semantic_hits = 0
    misses = 0
    kind_totals: Counter[str] = Counter()
    hits_by_kind: Counter[str] = Counter()
    semantic_by_kind: Counter[str] = Counter()
    false_hits_by_kind: Counter[str] = Counter()
    false_hit_examples: list[dict[str, Any]] = []
    stored_meta_by_prompt: dict[str, dict[str, Any]] = {}

    for row in workload_rows:
        kind = str(row["kind"])
        prompt = str(row["prompt"])
        req_id = str(row["request_id"])
        current_label = _ground_truth_label(row)
        kind_totals[kind] += 1

        req = ChatRequest(
            model=model_name,
            messages=[ChatMessage(role="user", content=prompt)],
        )

        hit = exact_cache.lookup(req) if exact_cache is not None else None
        if hit is None and semantic_cache is not None:
            hit = semantic_cache.lookup(req)

        if hit is None:
            misses += 1
            if exact_cache is not None:
                exact_cache.store(req, placeholder)
            if semantic_cache is not None:
                semantic_cache.store(req, placeholder)
            stored_meta_by_prompt.setdefault(
                prompt.strip(),
                {"request_id": req_id, "kind": kind, "label": current_label},
            )
        elif hit.hit_type == "exact":
            exact_hits += 1
            hits_by_kind[kind] += 1
        else:
            semantic_hits += 1
            hits_by_kind[kind] += 1
            semantic_by_kind[kind] += 1

            if kind in ("faq", "hard"):
                matched = stored_meta_by_prompt.get(hit.matched_prompt or "")
                is_match = (
                    matched is not None
                    and matched["kind"] == kind
                    and _labels_match(kind, matched["label"], current_label)
                )
                if not is_match:
                    false_hits_by_kind[kind] += 1
                    if len(false_hit_examples) < examples_limit:
                        false_hit_examples.append(
                            {
                                "mix": mix_name,
                                "config": cfg_name,
                                "kind": kind,
                                "request_id": req_id,
                                "current_prompt": prompt,
                                "current_label": current_label,
                                "matched_request_id": (
                                    matched["request_id"] if matched else None
                                ),
                                "matched_prompt": hit.matched_prompt,
                                "matched_label": (
                                    matched["label"] if matched else None
                                ),
                                "similarity": (
                                    round(hit.similarity, 6)
                                    if hit.similarity is not None
                                    else None
                                ),
                            }
                        )

    total = len(workload_rows)
    total_hits = exact_hits + semantic_hits
    labeled_sem = semantic_by_kind["faq"] + semantic_by_kind["hard"]
    total_false = false_hits_by_kind["faq"] + false_hits_by_kind["hard"]

    per_kind_cost = {
        k: compute_cost(pricing, priced_model, *token_averages[k])
        for k in ("faq", "medium", "hard")
    }
    baseline_cost = sum(kind_totals[k] * per_kind_cost[k] for k in kind_totals)
    cost_avoided = sum(hits_by_kind[k] * per_kind_cost[k] for k in hits_by_kind)
    cost_with_cache = baseline_cost - cost_avoided

    metrics = {
        "mix": mix_name,
        "config": cfg_name,
        "requests": total,
        "exact_hits": exact_hits,
        "semantic_hits": semantic_hits,
        "misses": misses,
        "hit_rate": round(total_hits / total, 6) if total else 0.0,
        "faq_hit_rate": (
            round(hits_by_kind["faq"] / kind_totals["faq"], 6)
            if kind_totals["faq"]
            else 0.0
        ),
        "medium_hit_rate": (
            round(hits_by_kind["medium"] / kind_totals["medium"], 6)
            if kind_totals["medium"]
            else 0.0
        ),
        "hard_hit_rate": (
            round(hits_by_kind["hard"] / kind_totals["hard"], 6)
            if kind_totals["hard"]
            else 0.0
        ),
        "false_hits": total_false,
        "false_hit_rate": (
            round(total_false / labeled_sem, 6) if labeled_sem else 0.0
        ),
        "faq_false_hit_rate": (
            round(false_hits_by_kind["faq"] / semantic_by_kind["faq"], 6)
            if semantic_by_kind["faq"]
            else 0.0
        ),
        "hard_false_hit_rate": (
            round(false_hits_by_kind["hard"] / semantic_by_kind["hard"], 6)
            if semantic_by_kind["hard"]
            else 0.0
        ),
        "medium_false_hit_rate": "unlabeled",
        "estimated_cost_avoided_usd": round(cost_avoided, 6),
        "cost_per_1k_without_cache_usd": (
            round((baseline_cost / total) * 1000.0, 6) if total else 0.0
        ),
        "cost_per_1k_with_cache_usd": (
            round((cost_with_cache / total) * 1000.0, 6) if total else 0.0
        ),
    }
    return metrics, false_hit_examples


def save_experiment_outputs(
    report: dict[str, Any],
    examples: list[dict[str, Any]],
    results_dir: Path,
    out_name: str,
) -> tuple[Path, Path, Path, Path]:
    """Write JSON report, CSV table, details JSONL, and plot PNG."""
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"{out_name}.json"
    csv_path = results_dir / f"{out_name}.csv"
    details_path = results_dir / f"{out_name}.details.jsonl"
    plot_path = results_dir / f"{out_name}.png"

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")

    rows: list[dict[str, Any]] = report["rows"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with details_path.open("w", encoding="utf-8") as fh:
        for item in examples:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    save_plot(rows, plot_path)
    return json_path, csv_path, details_path, plot_path


def save_plot(rows: list[dict[str, Any]], plot_path: Path) -> None:
    """Plot hit rate and labeled false-hit rate by configuration across mixes."""
    df = pd.DataFrame(rows)
    configs = list(dict.fromkeys(df["config"].tolist()))
    mixes = list(dict.fromkeys(df["mix"].tolist()))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
    x = np.arange(len(configs))
    width = 0.8 / max(1, len(mixes))

    for idx, mix_name in enumerate(mixes):
        sub = df[df["mix"] == mix_name].set_index("config").reindex(configs)
        offset = (idx - (len(mixes) - 1) / 2.0) * width
        axes[0].bar(x + offset, sub["hit_rate"].astype(float), width, label=mix_name)
        axes[1].bar(
            x + offset, sub["false_hit_rate"].astype(float), width, label=mix_name
        )

    axes[0].set_title("Overall Cache Hit Rate")
    axes[0].set_ylabel("Hit Rate")
    axes[0].set_ylim(0.0, 1.05)

    axes[1].set_title("Semantic Cache False-Hit Rate (FAQ + Hard)")
    axes[1].set_ylabel("False-Hit Rate")
    axes[1].set_ylim(0.0, max(0.1, float(df["false_hit_rate"].max()) * 1.25))

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(configs, rotation=25, ha="right")
        ax.grid(True, axis="y", linestyle=":", alpha=0.6)
        ax.legend()

    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def run_cache_experiment(
    workloads_by_mix: dict[str, list[dict[str, Any]]],
    cfg: dict[str, Any],
    pricing: dict[str, ModelPrice],
    token_averages: dict[str, tuple[float, float]],
    token_source: str,
    results_dir: Path,
    tmp_base: Path,
    out_name: str,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    """Run all cache configurations across mixes and persist summary artifacts."""
    exp_cfg = cfg["cache_experiment"]
    cache_cfg = cfg["cache"]
    sweep_cfg = cfg["sweep"]

    thresholds = [float(t) for t in exp_cfg["semantic_thresholds"]]
    if float(cache_cfg["semantic_threshold"]) not in thresholds:
        thresholds.append(float(cache_cfg["semantic_threshold"]))
        thresholds.sort()

    configs = build_configurations(thresholds)
    ttl_s = float(cache_cfg["ttl_s"])
    max_entries = int(cache_cfg["max_entries"])
    priced_model = str(exp_cfg["priced_model"])
    examples_limit = int(exp_cfg["false_hit_examples_limit"])

    active_embedder: Embedder = embedder or MemoizedEmbedder(
        SentenceTransformerEmbedder(str(sweep_cfg["embedding_model"]))
    )

    tmp_base.mkdir(parents=True, exist_ok=True)
    run_tmp = tmp_base / f"{out_name}_{uuid.uuid4().hex[:8]}"
    run_tmp.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    examples: list[dict[str, Any]] = []
    start = time.perf_counter()
    total_processed = 0

    try:
        for mix_name, workload_rows in workloads_by_mix.items():
            for config in configs:
                cfg_tmp = run_tmp / f"{mix_name}_{config['name']}"
                cfg_tmp.mkdir(parents=True, exist_ok=True)
                metrics, cfg_examples = replay_configuration(
                    mix_name=mix_name,
                    config=config,
                    workload_rows=workload_rows,
                    model_name=priced_model,
                    embedder=active_embedder,
                    tmp_dir=cfg_tmp,
                    ttl_s=ttl_s,
                    max_entries=max_entries,
                    token_averages=token_averages,
                    pricing=pricing,
                    priced_model=priced_model,
                    examples_limit=examples_limit,
                )
                rows.append(metrics)
                examples.extend(cfg_examples)
                total_processed += len(workload_rows)
    finally:
        gc.collect()
        shutil.rmtree(run_tmp, ignore_errors=True)
        if tmp_base.exists() and not any(tmp_base.iterdir()):
            tmp_base.rmdir()

    elapsed_s = max(time.perf_counter() - start, 1e-9)
    rps = total_processed / elapsed_s

    report = {
        "out_name": out_name,
        "priced_model": priced_model,
        "token_source": token_source,
        "token_averages": {
            kind: {
                "avg_prompt_tokens": round(vals[0], 2),
                "avg_completion_tokens": round(vals[1], 2),
            }
            for kind, vals in token_averages.items()
        },
        "total_requests_processed": total_processed,
        "elapsed_s": round(elapsed_s, 3),
        "requests_per_second": round(rps, 2),
        "rows": rows,
    }
    save_experiment_outputs(report, examples, results_dir, out_name)
    return report


def print_report(report: dict[str, Any], notice: str | None) -> None:
    """Print the cache experiment table, token source notice, and throughput."""
    if notice:
        print(notice)
    print(
        f"Token averages source: {report['token_source']} "
        f"(priced with {report['priced_model']})"
    )
    df = pd.DataFrame(report["rows"])
    cols = [
        "mix",
        "config",
        "exact_hits",
        "semantic_hits",
        "misses",
        "hit_rate",
        "false_hit_rate",
        "faq_false_hit_rate",
        "hard_false_hit_rate",
        "medium_false_hit_rate",
        "estimated_cost_avoided_usd",
        "cost_per_1k_without_cache_usd",
        "cost_per_1k_with_cache_usd",
    ]
    print(df[cols].to_string(index=False))
    print(
        f"\nElapsed: {report['elapsed_s']:.3f}s | "
        f"Processed: {report['total_requests_processed']} requests "
        f"({report['requests_per_second']:.2f} req/s)"
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run offline cache threshold experiment across workloads."
    )
    parser.add_argument(
        "--mix",
        required=True,
        choices=["default", "hard_heavy", "repeat_heavy", "all"],
    )
    parser.add_argument("--out", required=True, type=str)
    return parser.parse_args()


def main() -> None:
    """Load workloads and baselines, replay cache configs, and write results."""
    args = _parse_args()
    cfg = load_yaml(_ROOT / "configs" / "settings.yaml")
    exp_cfg = cfg["cache_experiment"]

    mix_names = (
        list(exp_cfg["mixes"]) if args.mix == "all" else [args.mix]
    )
    workloads_dir = _ROOT / str(exp_cfg["workloads_dir"])
    workloads_by_mix: dict[str, list[dict[str, Any]]] = {}
    for mix_name in mix_names:
        path = workloads_dir / f"{mix_name}.jsonl"
        if not path.exists():
            raise SystemExit(f"Workload file not found: {path}")
        workloads_by_mix[mix_name] = load_jsonl(path)

    token_averages, token_source, notice = resolve_token_averages(
        runs_dir=_ROOT / str(exp_cfg["runs_dir"]),
        primary_name=str(exp_cfg["primary_baseline"]),
        fallback_name=str(exp_cfg["fallback_baseline"]),
    )
    pricing = load_pricing(_ROOT / str(cfg["gateway"]["pricing_path"]))

    report = run_cache_experiment(
        workloads_by_mix=workloads_by_mix,
        cfg=cfg,
        pricing=pricing,
        token_averages=token_averages,
        token_source=token_source,
        results_dir=_ROOT / str(exp_cfg["results_dir"]),
        tmp_base=_ROOT / str(exp_cfg["tmp_dir"]),
        out_name=args.out,
    )
    print_report(report, notice)


if __name__ == "__main__":
    main()
