import csv
import json
from pathlib import Path

import pytest

from eval.router_probe import evaluate_probes, load_probes, save_probe_outputs


class _StubRouter:
    def __init__(self, mapping: dict[str, tuple[str, str]]) -> None:
        self.mapping = mapping

    def route(self, prompt: str) -> tuple[str, str]:
        return self.mapping[prompt]


def test_evaluate_probes_accuracy_and_wasted_risk(tmp_path: Path) -> None:
    """Verify per-category accuracy, wasted_spend, quality_risk, and saved files."""
    probe_file = tmp_path / "probes.yaml"
    probe_file.write_text(
        "\n".join(
            [
                "probes:",
                "  - id: p1",
                "    category: cat_local",
                "    expected: local",
                '    prompt: "faq one"',
                "  - id: p2",
                "    category: cat_local",
                "    expected: local",
                '    prompt: "faq two"',
                "  - id: p3",
                "    category: cat_hosted",
                "    expected: hosted",
                '    prompt: "math one"',
                "  - id: p4",
                "    category: cat_hosted",
                "    expected: hosted",
                '    prompt: "math two"',
            ]
        ),
        encoding="utf-8",
    )
    probes = load_probes(probe_file)

    # Rule router: 1 wasted spend (p2 -> hosted) and 1 quality risk (p3 -> local).
    rule_router = _StubRouter(
        {
            "faq one": ("local", "default_local"),
            "faq two": ("hosted", "numbers>=2"),
            "math one": ("local", "default_local"),
            "math two": ("hosted", "keyword:total"),
        }
    )
    # Embedding router: 100% accurate.
    emb_router = _StubRouter(
        {
            "faq one": ("local", "p=0.1"),
            "faq two": ("local", "p=0.2"),
            "math one": ("hosted", "p=0.9"),
            "math two": ("hosted", "p=0.95"),
        }
    )

    report = evaluate_probes(probes, rule_router, emb_router)
    rule_stats = report["summary"]["rule_router"]
    assert rule_stats["overall_accuracy"] == pytest.approx(0.5)
    assert rule_stats["accuracy_by_category"]["cat_local"] == pytest.approx(0.5)
    assert rule_stats["accuracy_by_category"]["cat_hosted"] == pytest.approx(0.5)
    assert rule_stats["wasted_spend"] == 1
    assert rule_stats["quality_risk"] == 1

    emb_stats = report["summary"]["embedding_router"]
    assert emb_stats["overall_accuracy"] == pytest.approx(1.0)
    assert emb_stats["wasted_spend"] == 0
    assert emb_stats["quality_risk"] == 0

    json_path, csv_path = save_probe_outputs(report, tmp_path / "out")
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["embedding_model_loaded"] is True
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 4


def test_evaluate_probes_without_embedding_model_and_real_probe_file() -> None:
    """Verify probe evaluation without embedding model and check project probe file."""
    root = Path(__file__).resolve().parent.parent
    probes = load_probes(root / "configs" / "router_probes.yaml")
    assert len(probes) == 19
    assert probes[0]["id"] == "p01"
    assert probes[-1]["id"] == "p19"

    stub = _StubRouter({p["prompt"]: ("local", "stub") for p in probes})
    report = evaluate_probes(probes, stub, embedding_router=None)
    assert report["embedding_model_loaded"] is False
    assert "embedding_router" not in report["summary"]
    assert report["summary"]["rule_router"]["wasted_spend"] == 0
    assert report["summary"]["rule_router"]["quality_risk"] == 9
