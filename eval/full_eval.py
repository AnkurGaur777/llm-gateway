import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.score import load_jsonl, percentile, score_hard_row

CONFIG_ORDER = (
    "always_hosted",
    "always_local",
    "router_only",
    "router_plus_cache",
)

QUALITY_CAVEAT = (
    "Quality of FAQ/medium answers was not re-judged for this run; "
    "cache effects on those are reported via hit and false-hit rates only."
)
LATENCY_NOTE = "Local model latency reflects CPU/local hardware speed on this PC."

_CSV_FIELDS = [
    "config",
    "requests",
    "hard_requests",
    "hard_accuracy",
    "hard_accuracy_ci_low",
    "hard_accuracy_ci_high",
    "cost_per_1k_usd",
    "cost_per_1k_ci_low",
    "cost_per_1k_ci_high",
    "hosted_share",
    "hosted_share_ci_low",
    "hosted_share_ci_high",
    "mean_latency_ms",
    "mean_latency_ci_low",
    "mean_latency_ci_high",
    "p50_latency_ms",
    "p50_latency_ci_low",
    "p50_latency_ci_high",
    "p95_latency_ms",
    "p95_latency_ci_low",
    "p95_latency_ci_high",
    "truncated_count",
    "truncated_ci_low",
    "truncated_ci_high",
    "error_count",
    "error_ci_low",
    "error_ci_high",
]


def wilson_ci(
    successes: int, total: int, z: float = 1.959963984540054
) -> tuple[float, float, float]:
    """Return (rate, lower, upper) for a 95% Wilson score binomial interval."""
    if total <= 0:
        return 0.0, 0.0, 0.0
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def load_scored_details(details_paths: list[Path]) -> dict[tuple[str, str], str]:
    """Load precomputed scored_label entries keyed by (run_name, request_id)."""
    details: dict[tuple[str, str], str] = {}
    for path in details_paths:
        if not path.exists():
            continue
        for row in load_jsonl(path):
            run_name = row.get("run")
            req_id = row.get("request_id")
            label = row.get("scored_label")
            if run_name and req_id and label is not None:
                details[(str(run_name), str(req_id))] = str(label)
    return details


def _index_by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        indexed[str(row["request_id"])] = row
    return indexed


def _ci_bounds(samples: np.ndarray, decimals: int = 6) -> tuple[float, float]:
    low, high = np.percentile(samples, [2.5, 97.5])
    return round(float(low), decimals), round(float(high), decimals)


def _metric_with_ci(
    point: float, samples: np.ndarray, decimals: int = 6
) -> dict[str, float]:
    low, high = _ci_bounds(samples, decimals=decimals)
    return {
        "value": round(float(point), decimals),
        "ci_low": low,
        "ci_high": high,
    }


def _hard_correctness_vector(
    hard_ids: list[str],
    run_map: dict[str, dict[str, Any]],
    run_name: str,
    workload_by_id: dict[str, dict[str, Any]],
    scored_details: dict[tuple[str, str], str],
) -> np.ndarray:
    correct = np.zeros(len(hard_ids), dtype=float)
    for i, req_id in enumerate(hard_ids):
        row = run_map[req_id]
        label = scored_details.get((run_name, req_id))
        if label is None:
            label, _ = score_hard_row(row, str(workload_by_id[req_id]["reference"]))
        elif row.get("status") != "ok":
            label = "incomplete"
        correct[i] = 1.0 if label == "correct" else 0.0
    return correct


def _config_arrays(
    common_ids: list[str],
    run_map: dict[str, dict[str, Any]],
    force_zero_cost: bool = False,
) -> dict[str, np.ndarray]:
    n = len(common_ids)
    costs = np.zeros(n, dtype=float)
    hosted = np.zeros(n, dtype=float)
    latencies = np.zeros(n, dtype=float)
    truncated = np.zeros(n, dtype=float)
    errors = np.zeros(n, dtype=float)
    for i, req_id in enumerate(common_ids):
        row = run_map[req_id]
        costs[i] = 0.0 if force_zero_cost else float(row.get("cost_usd", 0.0))
        hosted[i] = 1.0 if row.get("route") == "hosted" else 0.0
        latencies[i] = float(row.get("latency_ms", 0.0))
        status = str(row.get("status") or "")
        truncated[i] = 1.0 if status == "truncated" else 0.0
        errors[i] = 1.0 if status not in ("ok", "truncated", "empty") else 0.0
    return {
        "costs": costs,
        "hosted": hosted,
        "latencies": latencies,
        "truncated": truncated,
        "errors": errors,
    }


def _summarize_config(
    config_name: str,
    arrays: dict[str, np.ndarray],
    hard_vec: np.ndarray,
    all_idx: np.ndarray,
    hard_idx: np.ndarray | None,
) -> dict[str, Any]:
    n = len(arrays["costs"])
    h = len(hard_vec)

    hard_acc = float(np.mean(hard_vec)) if h else 0.0
    hard_boot = (
        np.mean(hard_vec[hard_idx], axis=1)
        if hard_idx is not None and h
        else np.zeros(all_idx.shape[0])
    )

    cost_1k = float(np.mean(arrays["costs"]) * 1000.0) if n else 0.0
    cost_1k_boot = np.mean(arrays["costs"][all_idx], axis=1) * 1000.0

    hosted_share = float(np.mean(arrays["hosted"])) if n else 0.0
    hosted_boot = np.mean(arrays["hosted"][all_idx], axis=1)

    mean_lat = float(np.mean(arrays["latencies"])) if n else 0.0
    mean_lat_boot = np.mean(arrays["latencies"][all_idx], axis=1)

    p50_lat = percentile(arrays["latencies"].tolist(), 50.0)
    p50_lat_boot = np.percentile(arrays["latencies"][all_idx], 50.0, axis=1)

    p95_lat = percentile(arrays["latencies"].tolist(), 95.0)
    p95_lat_boot = np.percentile(arrays["latencies"][all_idx], 95.0, axis=1)

    trunc_cnt = float(np.sum(arrays["truncated"]))
    trunc_boot = np.sum(arrays["truncated"][all_idx], axis=1)

    err_cnt = float(np.sum(arrays["errors"]))
    err_boot = np.sum(arrays["errors"][all_idx], axis=1)

    return {
        "config": config_name,
        "requests": n,
        "hard_requests": h,
        "hard_accuracy": _metric_with_ci(hard_acc, hard_boot, decimals=6),
        "cost_per_1k_usd": _metric_with_ci(cost_1k, cost_1k_boot, decimals=6),
        "hosted_share": _metric_with_ci(hosted_share, hosted_boot, decimals=6),
        "mean_latency_ms": _metric_with_ci(mean_lat, mean_lat_boot, decimals=2),
        "p50_latency_ms": _metric_with_ci(p50_lat, p50_lat_boot, decimals=2),
        "p95_latency_ms": _metric_with_ci(p95_lat, p95_lat_boot, decimals=2),
        "truncated_count": _metric_with_ci(trunc_cnt, trunc_boot, decimals=2),
        "error_count": _metric_with_ci(err_cnt, err_boot, decimals=2),
    }


def _find_source_request_id(
    row: dict[str, Any],
    stored_misses: list[dict[str, Any]],
) -> str | None:
    for field in ("matched_request_id", "source_request_id"):
        if row.get(field):
            return str(row[field])

    content = str(row.get("content") or "")
    p_tok = int(row.get("prompt_tokens", 0))
    c_tok = int(row.get("completion_tokens", 0))
    routed_to = str(row.get("routed_to") or "")

    exact_meta = [
        m
        for m in stored_misses
        if m["content"] == content
        and m["prompt_tokens"] == p_tok
        and m["completion_tokens"] == c_tok
        and m["routed_to"] == routed_to
    ]
    if exact_meta:
        return str(exact_meta[0]["request_id"])

    by_tokens = [
        m
        for m in stored_misses
        if m["content"] == content
        and m["prompt_tokens"] == p_tok
        and m["completion_tokens"] == c_tok
    ]
    if by_tokens:
        return str(by_tokens[0]["request_id"])

    by_content = [m for m in stored_misses if m["content"] == content]
    if by_content:
        return str(by_content[0]["request_id"])
    return None


def _is_false_semantic_hit(
    curr_item: dict[str, Any],
    src_item: dict[str, Any] | None,
    tolerance: float = 1e-6,
) -> tuple[bool, bool, str | None]:
    """Return (is_labeled, is_false, missing_label_reason)."""
    if src_item is None:
        return False, False, "unresolved_source_request"

    curr_kind = str(curr_item["kind"])
    src_kind = str(src_item["kind"])
    if curr_kind != src_kind:
        return True, True, None

    if curr_kind == "faq":
        c_intent = curr_item.get("intent") or curr_item.get("reference")
        s_intent = src_item.get("intent") or src_item.get("reference")
        if c_intent is None or s_intent is None:
            return False, False, "faq.intent"
        return True, str(c_intent) != str(s_intent), None

    if curr_kind == "hard":
        c_ref = curr_item.get("reference")
        s_ref = src_item.get("reference")
        if c_ref is None or s_ref is None:
            return False, False, "hard.reference"
        try:
            c_num = float(str(c_ref).replace(",", "").strip())
            s_num = float(str(s_ref).replace(",", "").strip())
            return True, abs(c_num - s_num) > tolerance, None
        except ValueError:
            return True, str(c_ref) != str(s_ref), None

    same_source = (
        curr_item.get("source_dataset") is not None
        and curr_item.get("source_index") is not None
        and curr_item.get("source_dataset") == src_item.get("source_dataset")
        and curr_item.get("source_index") == src_item.get("source_index")
    )
    if same_source:
        return True, False, None
    return False, False, "medium.intent_and_repeat_type"


def analyze_cache_metrics(
    common_ids: list[str],
    workload_by_id: dict[str, dict[str, Any]],
    full_map: dict[str, dict[str, Any]],
    router_costs: np.ndarray,
    full_costs: np.ndarray,
    all_idx: np.ndarray,
    hard_ids: list[str],
    hard_full_vec: np.ndarray,
) -> dict[str, Any]:
    """Compute cache hit rates, cost avoided, false-hit Wilson CI, and hit/miss accuracy."""
    kind_counts: Counter[str] = Counter()
    exact_by_kind: Counter[str] = Counter()
    semantic_by_kind: Counter[str] = Counter()
    misses_by_kind: Counter[str] = Counter()

    stored_misses: list[dict[str, Any]] = []
    semantic_total = 0
    labeled_semantic = 0
    false_hits = 0
    unlabeled_semantic = 0
    missing_label_fields: set[str] = set()
    false_hit_examples: list[dict[str, Any]] = []

    for req_id in common_ids:
        row = full_map[req_id]
        w_item = workload_by_id[req_id]
        kind = str(w_item["kind"])
        cache_status = str(row.get("cache_status") or "miss")
        kind_counts[kind] += 1

        if cache_status == "exact_hit":
            exact_by_kind[kind] += 1
        elif cache_status == "semantic_hit":
            semantic_by_kind[kind] += 1
            semantic_total += 1
            if kind in ("medium", "hard") and (
                w_item.get("intent") is None or w_item.get("repeat_type") is None
            ):
                missing_label_fields.add(f"{kind}.intent")
                missing_label_fields.add(f"{kind}.repeat_type")

            src_id = _find_source_request_id(row, stored_misses)
            src_item = workload_by_id.get(src_id) if src_id is not None else None
            is_labeled, is_false, missing_reason = _is_false_semantic_hit(
                w_item, src_item
            )
            if missing_reason:
                missing_label_fields.add(missing_reason)
            if is_labeled:
                labeled_semantic += 1
                if is_false:
                    false_hits += 1
                    if len(false_hit_examples) < 10:
                        false_hit_examples.append(
                            {
                                "request_id": req_id,
                                "kind": kind,
                                "source_request_id": src_id,
                                "source_kind": src_item.get("kind") if src_item else None,
                                "prompt": w_item.get("prompt"),
                                "source_prompt": src_item.get("prompt") if src_item else None,
                            }
                        )
            else:
                unlabeled_semantic += 1
        else:
            misses_by_kind[kind] += 1
            if (
                row.get("status") == "ok"
                and row.get("finish_reason") == "stop"
                and row.get("route") not in ("fallback", "budget_downgrade")
                and str(row.get("content") or "").strip()
            ):
                stored_misses.append(
                    {
                        "request_id": req_id,
                        "content": str(row.get("content") or ""),
                        "prompt_tokens": int(row.get("prompt_tokens", 0)),
                        "completion_tokens": int(row.get("completion_tokens", 0)),
                        "routed_to": str(row.get("routed_to") or ""),
                    }
                )

    total_req = len(common_ids)
    total_exact = sum(exact_by_kind.values())
    total_sem = sum(semantic_by_kind.values())
    total_hits = total_exact + total_sem

    by_kind_rates: dict[str, dict[str, Any]] = {}
    for kind in ("faq", "medium", "hard"):
        cnt = kind_counts[kind]
        ex = exact_by_kind[kind]
        sem = semantic_by_kind[kind]
        by_kind_rates[kind] = {
            "requests": cnt,
            "exact_hits": ex,
            "semantic_hits": sem,
            "misses": misses_by_kind[kind],
            "hit_rate": round((ex + sem) / cnt, 6) if cnt else 0.0,
            "exact_hit_rate": round(ex / cnt, 6) if cnt else 0.0,
            "semantic_hit_rate": round(sem / cnt, 6) if cnt else 0.0,
        }

    saved_vec = router_costs - full_costs
    avoided_total = float(np.sum(saved_vec))
    avoided_total_boot = np.sum(saved_vec[all_idx], axis=1)
    avoided_1k = float(np.mean(saved_vec) * 1000.0) if total_req else 0.0
    avoided_1k_boot = np.mean(saved_vec[all_idx], axis=1) * 1000.0

    fh_rate, fh_low, fh_high = wilson_ci(false_hits, labeled_semantic)

    hit_correct = 0
    hit_total = 0
    miss_correct = 0
    miss_total = 0
    for idx, req_id in enumerate(hard_ids):
        cs = str(full_map[req_id].get("cache_status") or "miss")
        is_correct = int(hard_full_vec[idx] == 1.0)
        if cs in ("exact_hit", "semantic_hit"):
            hit_total += 1
            hit_correct += is_correct
        else:
            miss_total += 1
            miss_correct += is_correct

    return {
        "overall": {
            "requests": total_req,
            "exact_hits": total_exact,
            "semantic_hits": total_sem,
            "misses": sum(misses_by_kind.values()),
            "hit_rate": round(total_hits / total_req, 6) if total_req else 0.0,
            "exact_hit_rate": round(total_exact / total_req, 6) if total_req else 0.0,
            "semantic_hit_rate": round(total_sem / total_req, 6) if total_req else 0.0,
        },
        "by_kind": by_kind_rates,
        "cost_avoided_vs_router_only": {
            "total_usd": _metric_with_ci(avoided_total, avoided_total_boot, decimals=6),
            "per_1k_usd": _metric_with_ci(avoided_1k, avoided_1k_boot, decimals=6),
        },
        "semantic_false_hits": {
            "semantic_hits": semantic_total,
            "labeled_semantic_hits": labeled_semantic,
            "unlabeled_semantic_hits": unlabeled_semantic,
            "false_hits": false_hits,
            "false_hit_rate": round(fh_rate, 6),
            "wilson_ci_95": [round(fh_low, 6), round(fh_high, 6)],
            "missing_label_fields": sorted(missing_label_fields),
            "examples": false_hit_examples,
        },
        "hard_accuracy_hits_vs_misses": {
            "cache_hits": {
                "requests": hit_total,
                "correct": hit_correct,
                "accuracy": round(hit_correct / hit_total, 6) if hit_total else None,
            },
            "cache_misses": {
                "requests": miss_total,
                "correct": miss_correct,
                "accuracy": round(miss_correct / miss_total, 6) if miss_total else None,
            },
        },
    }


def evaluate_full_gateway(
    workload_rows: list[dict[str, Any]],
    runs_by_config: dict[str, tuple[str, list[dict[str, Any]]]],
    scored_details: dict[tuple[str, str], str],
    seed: int = 42,
    resamples: int = 10000,
) -> dict[str, Any]:
    """Compare all four gateway configurations with paired bootstrap 95% CIs."""
    workload_by_id = {str(r["request_id"]): r for r in workload_rows}
    ordered_ids = [str(r["request_id"]) for r in workload_rows]

    maps_by_config: dict[str, dict[str, dict[str, Any]]] = {}
    run_names_by_config: dict[str, str] = {}
    for cfg_name in CONFIG_ORDER:
        run_name, rows = runs_by_config[cfg_name]
        run_names_by_config[cfg_name] = run_name
        maps_by_config[cfg_name] = _index_by_id(rows)

    common_ids = [
        req_id
        for req_id in ordered_ids
        if all(req_id in maps_by_config[c] for c in CONFIG_ORDER)
    ]
    hard_ids = [
        req_id
        for req_id in common_ids
        if str(workload_by_id[req_id]["kind"]) == "hard"
    ]

    rng = np.random.default_rng(seed)
    n_all = len(common_ids)
    n_hard = len(hard_ids)
    all_idx = rng.integers(0, n_all, size=(resamples, n_all))
    hard_idx = rng.integers(0, n_hard, size=(resamples, n_hard)) if n_hard else None

    arrays_by_config = {
        cfg_name: _config_arrays(
            common_ids,
            maps_by_config[cfg_name],
            force_zero_cost=(cfg_name == "always_local"),
        )
        for cfg_name in CONFIG_ORDER
    }
    hard_vecs = {
        cfg_name: _hard_correctness_vector(
            hard_ids,
            maps_by_config[cfg_name],
            run_names_by_config[cfg_name],
            workload_by_id,
            scored_details,
        )
        for cfg_name in CONFIG_ORDER
    }

    configs_summary = [
        _summarize_config(
            cfg_name,
            arrays_by_config[cfg_name],
            hard_vecs[cfg_name],
            all_idx=all_idx,
            hard_idx=hard_idx,
        )
        for cfg_name in CONFIG_ORDER
    ]

    # Paired differences: (router_plus_cache - target).
    full_hard = hard_vecs["router_plus_cache"]
    hosted_hard = hard_vecs["always_hosted"]
    diff_hard_vec = full_hard - hosted_hard
    diff_hard_point = float(np.mean(diff_hard_vec)) if n_hard else 0.0
    diff_hard_boot = (
        np.mean(diff_hard_vec[hard_idx], axis=1)
        if hard_idx is not None and n_hard
        else np.zeros(resamples)
    )

    full_cost = arrays_by_config["router_plus_cache"]["costs"]
    hosted_cost = arrays_by_config["always_hosted"]["costs"]
    router_cost = arrays_by_config["router_only"]["costs"]

    diff_cost_hosted = full_cost - hosted_cost
    diff_cost_hosted_pt = float(np.mean(diff_cost_hosted) * 1000.0) if n_all else 0.0
    diff_cost_hosted_boot = np.mean(diff_cost_hosted[all_idx], axis=1) * 1000.0

    diff_cost_router = full_cost - router_cost
    diff_cost_router_pt = float(np.mean(diff_cost_router) * 1000.0) if n_all else 0.0
    diff_cost_router_boot = np.mean(diff_cost_router[all_idx], axis=1) * 1000.0

    paired_differences = {
        "router_plus_cache_minus_always_hosted_hard_accuracy": _metric_with_ci(
            diff_hard_point, diff_hard_boot, decimals=6
        ),
        "router_plus_cache_minus_always_hosted_cost_per_1k_usd": _metric_with_ci(
            diff_cost_hosted_pt, diff_cost_hosted_boot, decimals=6
        ),
        "router_plus_cache_minus_router_only_cost_per_1k_usd": _metric_with_ci(
            diff_cost_router_pt, diff_cost_router_boot, decimals=6
        ),
    }

    cache_metrics = analyze_cache_metrics(
        common_ids=common_ids,
        workload_by_id=workload_by_id,
        full_map=maps_by_config["router_plus_cache"],
        router_costs=router_cost,
        full_costs=full_cost,
        all_idx=all_idx,
        hard_ids=hard_ids,
        hard_full_vec=full_hard,
    )

    return {
        "seed": seed,
        "resamples": resamples,
        "workload_requests": len(workload_rows),
        "common_requests": n_all,
        "hard_requests": n_hard,
        "caveat": QUALITY_CAVEAT,
        "latency_note": LATENCY_NOTE,
        "configs": configs_summary,
        "paired_differences": paired_differences,
        "router_plus_cache_extra": cache_metrics,
    }


def _flatten_csv_row(cfg_entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "config": cfg_entry["config"],
        "requests": cfg_entry["requests"],
        "hard_requests": cfg_entry["hard_requests"],
        "hard_accuracy": cfg_entry["hard_accuracy"]["value"],
        "hard_accuracy_ci_low": cfg_entry["hard_accuracy"]["ci_low"],
        "hard_accuracy_ci_high": cfg_entry["hard_accuracy"]["ci_high"],
        "cost_per_1k_usd": cfg_entry["cost_per_1k_usd"]["value"],
        "cost_per_1k_ci_low": cfg_entry["cost_per_1k_usd"]["ci_low"],
        "cost_per_1k_ci_high": cfg_entry["cost_per_1k_usd"]["ci_high"],
        "hosted_share": cfg_entry["hosted_share"]["value"],
        "hosted_share_ci_low": cfg_entry["hosted_share"]["ci_low"],
        "hosted_share_ci_high": cfg_entry["hosted_share"]["ci_high"],
        "mean_latency_ms": cfg_entry["mean_latency_ms"]["value"],
        "mean_latency_ci_low": cfg_entry["mean_latency_ms"]["ci_low"],
        "mean_latency_ci_high": cfg_entry["mean_latency_ms"]["ci_high"],
        "p50_latency_ms": cfg_entry["p50_latency_ms"]["value"],
        "p50_latency_ci_low": cfg_entry["p50_latency_ms"]["ci_low"],
        "p50_latency_ci_high": cfg_entry["p50_latency_ms"]["ci_high"],
        "p95_latency_ms": cfg_entry["p95_latency_ms"]["value"],
        "p95_latency_ci_low": cfg_entry["p95_latency_ms"]["ci_low"],
        "p95_latency_ci_high": cfg_entry["p95_latency_ms"]["ci_high"],
        "truncated_count": cfg_entry["truncated_count"]["value"],
        "truncated_ci_low": cfg_entry["truncated_count"]["ci_low"],
        "truncated_ci_high": cfg_entry["truncated_count"]["ci_high"],
        "error_count": cfg_entry["error_count"]["value"],
        "error_ci_low": cfg_entry["error_count"]["ci_low"],
        "error_ci_high": cfg_entry["error_count"]["ci_high"],
    }


def save_outputs(
    report: dict[str, Any], results_dir: Path, out_name: str
) -> tuple[Path, Path, Path]:
    """Write JSON, CSV, and CI bar chart PNG outputs."""
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"{out_name}.json"
    csv_path = results_dir / f"{out_name}.csv"
    png_path = results_dir / f"{out_name}.png"

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")

    flat_rows = [_flatten_csv_row(cfg) for cfg in report["configs"]]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(flat_rows)

    _save_plot(report["configs"], png_path)
    return json_path, csv_path, png_path


def _save_plot(configs: list[dict[str, Any]], png_path: Path) -> None:
    labels = [c["config"] for c in configs]
    x = np.arange(len(labels))

    costs = [c["cost_per_1k_usd"]["value"] for c in configs]
    cost_err = [
        [max(0.0, c["cost_per_1k_usd"]["value"] - c["cost_per_1k_usd"]["ci_low"]) for c in configs],
        [max(0.0, c["cost_per_1k_usd"]["ci_high"] - c["cost_per_1k_usd"]["value"]) for c in configs],
    ]

    accs = [c["hard_accuracy"]["value"] for c in configs]
    acc_err = [
        [max(0.0, c["hard_accuracy"]["value"] - c["hard_accuracy"]["ci_low"]) for c in configs],
        [max(0.0, c["hard_accuracy"]["ci_high"] - c["hard_accuracy"]["value"]) for c in configs],
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(x, costs, yerr=cost_err, capsize=4, color="#4C78A8", alpha=0.9)
    axes[0].set_title("Cost per 1k Requests (95% CI)")
    axes[0].set_ylabel("USD")

    axes[1].bar(x, accs, yerr=acc_err, capsize=4, color="#54A24B", alpha=0.9)
    axes[1].set_title("Hard Accuracy (75 requests, 95% CI)")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.08)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.grid(True, axis="y", linestyle=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def print_report(report: dict[str, Any]) -> None:
    """Print comparison table, cache metrics, paired differences, and caveat."""
    rows = []
    for c in report["configs"]:
        rows.append(
            {
                "config": c["config"],
                "hard_acc": f"{c['hard_accuracy']['value']:.3f} [{c['hard_accuracy']['ci_low']:.3f}, {c['hard_accuracy']['ci_high']:.3f}]",
                "cost_per_1k": f"${c['cost_per_1k_usd']['value']:.4f} [${c['cost_per_1k_usd']['ci_low']:.4f}, ${c['cost_per_1k_usd']['ci_high']:.4f}]",
                "hosted_share": f"{c['hosted_share']['value']:.3f}",
                "mean_ms": f"{c['mean_latency_ms']['value']:.1f}",
                "p50_ms": f"{c['p50_latency_ms']['value']:.1f}",
                "p95_ms": f"{c['p95_latency_ms']['value']:.1f}",
                "trunc": int(c["truncated_count"]["value"]),
                "err": int(c["error_count"]["value"]),
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))

    extra = report["router_plus_cache_extra"]
    ov = extra["overall"]
    fh = extra["semantic_false_hits"]
    ca = extra["cost_avoided_vs_router_only"]["per_1k_usd"]
    hm = extra["hard_accuracy_hits_vs_misses"]
    print(
        f"\nCache (router_plus_cache): hit_rate={ov['hit_rate']:.3f} "
        f"(exact={ov['exact_hit_rate']:.3f}, semantic={ov['semantic_hit_rate']:.3f}), "
        f"cost_avoided/1k=${ca['value']:.4f} [${ca['ci_low']:.4f}, ${ca['ci_high']:.4f}]"
    )
    print(
        f"Semantic false hits: {fh['false_hits']}/{fh['labeled_semantic_hits']} "
        f"(rate={fh['false_hit_rate']:.3f}, Wilson 95% CI={fh['wilson_ci_95']}, "
        f"unlabeled={fh['unlabeled_semantic_hits']}, missing_fields={fh['missing_label_fields']})"
    )
    print(
        f"Hard accuracy on cache hits vs misses: "
        f"hits={hm['cache_hits']['accuracy']} (n={hm['cache_hits']['requests']}), "
        f"misses={hm['cache_misses']['accuracy']} (n={hm['cache_misses']['requests']})"
    )
    diffs = report["paired_differences"]
    print("\nPaired differences (95% CI):")
    for name, d in diffs.items():
        print(f"  {name}: {d['value']:.6f} [{d['ci_low']:.6f}, {d['ci_high']:.6f}]")

    print(f"\nNote: {report['latency_note']}")
    print(report["caveat"])


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze full-gateway evaluation runs.")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument(
        "--workload",
        type=Path,
        default=Path("data/workloads/default.sample500.jsonl"),
    )
    parser.add_argument(
        "--hosted-run",
        type=Path,
        default=Path("results/runs/baseline_a_strong.jsonl"),
    )
    parser.add_argument(
        "--local-run",
        type=Path,
        default=Path("results/runs/baseline_b_local.jsonl"),
    )
    parser.add_argument(
        "--router-run",
        type=Path,
        default=Path("results/runs/e2e_router.jsonl"),
    )
    parser.add_argument(
        "--full-run",
        type=Path,
        default=Path("results/runs/e2e_full.jsonl"),
    )
    return parser.parse_args()


def _resolve(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else root / path


def main() -> None:
    """Load baseline, router, and full-gateway runs, compute metrics/CIs, and save."""
    args = _parse_args()
    workload_rows = load_jsonl(_resolve(_ROOT, args.workload))

    hosted_path = _resolve(_ROOT, args.hosted_run)
    local_path = _resolve(_ROOT, args.local_run)
    router_path = _resolve(_ROOT, args.router_run)
    full_path = _resolve(_ROOT, args.full_run)

    runs_by_config = {
        "always_hosted": (hosted_path.stem, load_jsonl(hosted_path)),
        "always_local": (local_path.stem, load_jsonl(local_path)),
        "router_only": (router_path.stem, load_jsonl(router_path)),
        "router_plus_cache": (full_path.stem, load_jsonl(full_path)),
    }
    details_dir = _ROOT / "results" / "scores"
    details_paths = sorted(details_dir.glob("*.details.jsonl")) if details_dir.exists() else []
    scored_details = load_scored_details(details_paths)

    report = evaluate_full_gateway(
        workload_rows=workload_rows,
        runs_by_config=runs_by_config,
        scored_details=scored_details,
        seed=args.seed,
        resamples=args.resamples,
    )
    save_outputs(report, _ROOT / "results" / "full_eval", args.out)
    print_report(report)


if __name__ == "__main__":
    main()
