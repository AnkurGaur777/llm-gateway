import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from gateway.router import EmbeddingRouter, Router, RuleRouter

_CSV_FIELDS = [
    "id",
    "category",
    "expected",
    "rule_decision",
    "rule_reason",
    "rule_match",
    "embedding_decision",
    "embedding_reason",
    "embedding_match",
]


def load_yaml(path: Path) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_probes(path: Path) -> list[dict[str, str]]:
    """Load hand-written router probe definitions from YAML."""
    raw = load_yaml(path)
    return [
        {
            "id": str(item["id"]),
            "category": str(item["category"]),
            "expected": str(item["expected"]),
            "prompt": str(item["prompt"]),
        }
        for item in (raw.get("probes") or [])
    ]


def _summarize_router(
    rows: list[dict[str, Any]], decision_key: str, match_key: str
) -> dict[str, Any]:
    total = len(rows)
    matches = sum(1 for row in rows if row[match_key] is True)
    by_cat: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        by_cat[row["category"]].append(bool(row[match_key]))

    accuracy_by_category = {
        cat: round(sum(flags) / len(flags), 6) for cat, flags in by_cat.items()
    }
    wasted_spend = sum(
        1
        for row in rows
        if row["expected"] == "local" and row[decision_key] == "hosted"
    )
    quality_risk = sum(
        1
        for row in rows
        if row["expected"] == "hosted" and row[decision_key] == "local"
    )
    return {
        "total_probes": total,
        "overall_accuracy": round(matches / total, 6) if total else 0.0,
        "accuracy_by_category": accuracy_by_category,
        "wasted_spend": wasted_spend,
        "quality_risk": quality_risk,
    }


def evaluate_probes(
    probes: list[dict[str, str]],
    rule_router: Router,
    embedding_router: Router | None = None,
) -> dict[str, Any]:
    """Evaluate rule and optional embedding routers on the probe set."""
    rows: list[dict[str, Any]] = []
    for probe in probes:
        rule_decision, rule_reason = rule_router.route(probe["prompt"])
        rule_match = rule_decision == probe["expected"]

        if embedding_router is not None:
            emb_decision, emb_reason = embedding_router.route(probe["prompt"])
            emb_match: bool | None = emb_decision == probe["expected"]
        else:
            emb_decision, emb_reason, emb_match = None, None, None

        rows.append(
            {
                "id": probe["id"],
                "category": probe["category"],
                "expected": probe["expected"],
                "rule_decision": rule_decision,
                "rule_reason": rule_reason,
                "rule_match": rule_match,
                "embedding_decision": emb_decision,
                "embedding_reason": emb_reason,
                "embedding_match": emb_match,
            }
        )

    summary: dict[str, Any] = {
        "rule_router": _summarize_router(rows, "rule_decision", "rule_match"),
    }
    if embedding_router is not None:
        summary["embedding_router"] = _summarize_router(
            rows, "embedding_decision", "embedding_match"
        )

    return {
        "embedding_model_loaded": embedding_router is not None,
        "probes": rows,
        "summary": summary,
    }


def save_probe_outputs(
    report: dict[str, Any], results_dir: Path
) -> tuple[Path, Path]:
    """Write probe.json and probe.csv into the router results directory."""
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "probe.json"
    csv_path = results_dir / "probe.csv"

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(report["probes"])

    return json_path, csv_path


def print_probe_report(report: dict[str, Any]) -> None:
    """Print per-probe results, category accuracies, and wasted/risk counts."""
    table_rows = []
    for row in report["probes"]:
        emb_disp = (
            f"{row['embedding_decision']} ({row['embedding_reason']})"
            if row["embedding_decision"] is not None
            else "-"
        )
        table_rows.append(
            {
                "id": row["id"],
                "category": row["category"],
                "expected": row["expected"],
                "rule": f"{row['rule_decision']} ({row['rule_reason']})",
                "rule_ok": row["rule_match"],
                "embedding": emb_disp,
                "emb_ok": "-" if row["embedding_match"] is None else row["embedding_match"],
            }
        )

    print(pd.DataFrame(table_rows).to_string(index=False))

    for router_name, stats in report["summary"].items():
        print(
            f"\n{router_name}: overall_accuracy={stats['overall_accuracy']:.4f} | "
            f"wasted_spend={stats['wasted_spend']} | "
            f"quality_risk={stats['quality_risk']}"
        )
        for cat, acc in stats["accuracy_by_category"].items():
            print(f"  {cat}: {acc:.4f}")


def main() -> None:
    """Load probes and configured routers, evaluate probes, and save outputs."""
    cfg = load_yaml(_ROOT / "configs" / "settings.yaml")
    router_cfg = cfg["router"]
    probes_path = _ROOT / str(router_cfg["probes_path"])
    model_path = _ROOT / str(router_cfg["model_path"])
    results_dir = _ROOT / str(router_cfg["results_dir"])

    probes = load_probes(probes_path)
    rule_router = RuleRouter.from_config(router_cfg)
    embedding_router = (
        EmbeddingRouter.load(model_path) if model_path.exists() else None
    )

    report = evaluate_probes(probes, rule_router, embedding_router)
    save_probe_outputs(report, results_dir)
    print_probe_report(report)


if __name__ == "__main__":
    main()
