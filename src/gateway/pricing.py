from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelPrice:
    """Per-million token prices in USD for a model."""

    input_per_1m: float
    output_per_1m: float


def load_pricing(path: Path) -> dict[str, ModelPrice]:
    """Load per-model token pricing from a YAML file."""
    with path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    models = raw.get("models") or {}
    return {
        str(name): ModelPrice(
            input_per_1m=float(spec["input_per_1m"]),
            output_per_1m=float(spec["output_per_1m"]),
        )
        for name, spec in models.items()
    }


def compute_cost(
    pricing: dict[str, ModelPrice],
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Compute request cost in USD from token counts, defaulting unpriced models to zero."""
    price = pricing.get(model)
    if price is None:
        return 0.0
    return (
        prompt_tokens * price.input_per_1m
        + completion_tokens * price.output_per_1m
    ) / 1_000_000.0
