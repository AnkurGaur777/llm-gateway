from pathlib import Path

import pytest

from gateway.pricing import ModelPrice, compute_cost, load_pricing


def test_load_project_pricing_local_model_is_free() -> None:
    """Verify configured local model has zero input and output cost."""
    root = Path(__file__).resolve().parent.parent
    pricing = load_pricing(root / "configs" / "pricing.yaml")

    assert "llama3.2:3b" in pricing
    assert compute_cost(pricing, "llama3.2:3b", 1500, 400) == 0.0


def test_compute_cost_nonzero_rates(tmp_path: Path) -> None:
    """Verify USD calculation from per-million token rates."""
    pricing_file = tmp_path / "pricing.yaml"
    pricing_file.write_text(
        "\n".join(
            [
                'price_checked_date: "2026-12-01"',
                "models:",
                "  sample-model:",
                "    input_per_1m: 0.50",
                "    output_per_1m: 1.50",
            ]
        ),
        encoding="utf-8",
    )
    pricing = load_pricing(pricing_file)

    cost = compute_cost(pricing, "sample-model", prompt_tokens=2000, completion_tokens=1000)
    expected = (2000 * 0.50 + 1000 * 1.50) / 1_000_000.0
    assert cost == pytest.approx(expected)


def test_compute_cost_unpriced_model_defaults_to_zero() -> None:
    """Verify models absent from pricing config return zero cost."""
    pricing = {"known": ModelPrice(input_per_1m=1.0, output_per_1m=2.0)}
    assert compute_cost(pricing, "unknown-model", 500, 200) == 0.0
