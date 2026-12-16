import argparse
import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from datasets import load_dataset

_NUMERIC_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


@dataclass(frozen=True)
class SourceItem:
    """Single source item drawn from an evaluation dataset."""

    prompt: str
    reference: str
    source_dataset: str
    source_index: int
    intent: str | None = None


def load_config(path: Path) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def extract_gsm8k_answer(answer_text: str) -> str:
    """Extract the final numeric answer following the #### marker in GSM8K."""
    if "####" not in answer_text:
        raise ValueError("Missing #### answer delimiter")
    raw = answer_text.rsplit("####", maxsplit=1)[1].strip()
    cleaned = raw.replace(",", "").lstrip("$").rstrip(".")
    if not _NUMERIC_RE.match(cleaned):
        raise ValueError(f"Non-numeric GSM8K answer: {raw!r}")
    return cleaned


def load_faq_pool(dataset_name: str, splits: list[str]) -> dict[str, list[SourceItem]]:
    """Load Banking77 queries grouped by intent label."""
    dataset = load_dataset(dataset_name)
    label_names: list[str] = dataset[splits[0]].features["label"].names
    grouped: dict[str, list[SourceItem]] = {name: [] for name in label_names}
    seen_texts: dict[str, set[str]] = {name: set() for name in label_names}

    global_idx = 0
    for split in splits:
        for row in dataset[split]:
            intent = label_names[int(row["label"])]
            text = str(row["text"]).strip()
            if text and text not in seen_texts[intent]:
                seen_texts[intent].add(text)
                grouped[intent].append(
                    SourceItem(
                        prompt=text,
                        reference=intent,
                        source_dataset=dataset_name,
                        source_index=global_idx,
                        intent=intent,
                    )
                )
            global_idx += 1

    return {intent: items for intent, items in grouped.items() if items}


def load_medium_pool(
    dataset_name: str,
    splits: list[str],
    categories: list[str],
    empty_context_only: bool,
    max_prompt_chars: int,
) -> list[SourceItem]:
    """Load filtered Dolly prompts for medium-complexity requests."""
    dataset = load_dataset(dataset_name)
    allowed = set(categories)
    items: list[SourceItem] = []

    global_idx = 0
    for split in splits:
        for row in dataset[split]:
            category = str(row.get("category", "")).strip()
            context = str(row.get("context") or "").strip()
            instruction = str(row.get("instruction") or "").strip()
            response = str(row.get("response") or "").strip()

            keep = (
                category in allowed
                and (not empty_context_only or not context)
                and bool(instruction)
                and bool(response)
                and len(instruction) <= max_prompt_chars
            )
            if keep:
                items.append(
                    SourceItem(
                        prompt=instruction,
                        reference=response,
                        source_dataset=dataset_name,
                        source_index=global_idx,
                    )
                )
            global_idx += 1

    return items


def load_hard_pool(
    dataset_name: str, config_name: str, splits: list[str]
) -> list[SourceItem]:
    """Load GSM8K math questions with extracted numeric reference answers."""
    dataset = load_dataset(dataset_name, config_name)
    items: list[SourceItem] = []

    global_idx = 0
    for split in splits:
        for row in dataset[split]:
            question = str(row.get("question") or "").strip()
            answer = str(row.get("answer") or "")
            if question:
                try:
                    numeric_ref = extract_gsm8k_answer(answer)
                except ValueError:
                    global_idx += 1
                    continue
                items.append(
                    SourceItem(
                        prompt=question,
                        reference=numeric_ref,
                        source_dataset=dataset_name,
                        source_index=global_idx,
                    )
                )
            global_idx += 1

    return items


def _allocate_counts(total: int, mix: dict[str, float]) -> dict[str, int]:
    faq_count = round(total * float(mix["faq"]))
    medium_count = round(total * float(mix["medium"]))
    hard_count = total - faq_count - medium_count
    return {"faq": faq_count, "medium": medium_count, "hard": hard_count}


def _sample_pool(
    pool: list[SourceItem], needed: int, rng: random.Random
) -> list[SourceItem]:
    if not pool:
        raise ValueError("Source pool is empty")
    if needed <= len(pool):
        return rng.sample(pool, needed)
    return [rng.choice(pool) for _ in range(needed)]


def _pick_faq_item(
    intents: list[str],
    weights: list[float],
    faq_pool: dict[str, list[SourceItem]],
    seen_by_intent: dict[str, list[SourceItem]],
    exact_frac: float,
    paraphrase_frac: float,
    rng: random.Random,
) -> tuple[SourceItem, str]:
    intent = rng.choices(intents, weights=weights, k=1)[0]
    candidates = faq_pool[intent]
    seen = seen_by_intent.get(intent, [])
    roll = rng.random()

    if roll < exact_frac and seen:
        return rng.choice(seen), "exact"

    if roll < exact_frac + paraphrase_frac and seen:
        seen_prompts = {item.prompt for item in seen}
        unseen = [item for item in candidates if item.prompt not in seen_prompts]
        if unseen:
            chosen = rng.choice(unseen)
            seen_by_intent.setdefault(intent, []).append(chosen)
            return chosen, "paraphrase"
        diff = [item for item in candidates if item.prompt != seen[-1].prompt]
        if diff:
            chosen = rng.choice(diff)
            seen_by_intent.setdefault(intent, []).append(chosen)
            return chosen, "paraphrase"

    seen_prompts = {item.prompt for item in seen}
    unseen = [item for item in candidates if item.prompt not in seen_prompts]
    chosen = rng.choice(unseen) if unseen else rng.choice(candidates)
    seen_by_intent.setdefault(intent, []).append(chosen)
    return chosen, "fresh"


def generate_workload(
    mix_name: str,
    cfg: dict[str, Any],
    faq_pool: dict[str, list[SourceItem]],
    medium_pool: list[SourceItem],
    hard_pool: list[SourceItem],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate a deterministic request workload and summary for one traffic mix."""
    seed = int(cfg["seed"])
    total = int(cfg["total_requests"])
    mix = cfg["mixes"][mix_name]
    faq_cfg = cfg["faq"]

    rng = random.Random(seed)
    counts = _allocate_counts(total, mix)
    kinds = (
        ["faq"] * counts["faq"]
        + ["medium"] * counts["medium"]
        + ["hard"] * counts["hard"]
    )
    rng.shuffle(kinds)

    intents = sorted(faq_pool.keys())
    rng.shuffle(intents)
    exponent = float(faq_cfg["zipf_exponent"])
    weights = [1.0 / ((rank + 1) ** exponent) for rank in range(len(intents))]
    exact_frac = float(faq_cfg["exact_repeat_fraction"])
    paraphrase_frac = float(faq_cfg["paraphrase_fraction"])

    medium_iter = iter(_sample_pool(medium_pool, counts["medium"], rng))
    hard_iter = iter(_sample_pool(hard_pool, counts["hard"], rng))
    seen_by_intent: dict[str, list[SourceItem]] = {}

    records: list[dict[str, Any]] = []
    for idx, kind in enumerate(kinds):
        if kind == "faq":
            item, repeat_type = _pick_faq_item(
                intents=intents,
                weights=weights,
                faq_pool=faq_pool,
                seen_by_intent=seen_by_intent,
                exact_frac=exact_frac,
                paraphrase_frac=paraphrase_frac,
                rng=rng,
            )
        elif kind == "medium":
            item = next(medium_iter)
            repeat_type = None
        else:
            item = next(hard_iter)
            repeat_type = None

        records.append(
            {
                "request_id": f"{mix_name}-{idx:04d}",
                "kind": kind,
                "prompt": item.prompt,
                "reference": item.reference,
                "intent": item.intent,
                "repeat_type": repeat_type,
                "source_dataset": item.source_dataset,
                "source_index": item.source_index,
            }
        )

    kind_counts = Counter(row["kind"] for row in records)
    repeat_counts = Counter(row["repeat_type"] or "none" for row in records)
    summary = {
        "mix_name": mix_name,
        "seed": seed,
        "total_requests": len(records),
        "mix_fractions": {k: float(v) for k, v in mix.items()},
        "counts_by_kind": dict(kind_counts),
        "counts_by_repeat_type": dict(repeat_counts),
    }
    return records, summary


def save_workload(
    records: list[dict[str, Any]],
    summary: dict[str, Any],
    output_dir: Path,
    mix_name: str,
) -> tuple[Path, Path]:
    """Write workload JSONL and summary JSON files to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / f"{mix_name}.jsonl"
    summary_path = output_dir / f"{mix_name}.summary.json"

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for row in records:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    return jsonl_path, summary_path


def print_summary_table(summaries: list[dict[str, Any]]) -> None:
    """Print a summary table of generated workloads using pandas."""
    rows = []
    for item in summaries:
        kinds = item["counts_by_kind"]
        repeats = item["counts_by_repeat_type"]
        rows.append(
            {
                "mix": item["mix_name"],
                "total": item["total_requests"],
                "faq": kinds.get("faq", 0),
                "medium": kinds.get("medium", 0),
                "hard": kinds.get("hard", 0),
                "exact": repeats.get("exact", 0),
                "paraphrase": repeats.get("paraphrase", 0),
                "fresh": repeats.get("fresh", 0),
            }
        )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate gateway evaluation workloads.")
    parser.add_argument("mix", help="Mix name from configs/workload.yaml or 'all'.")
    return parser.parse_args()


def main() -> None:
    """Load source datasets and generate requested traffic workloads."""
    args = _parse_args()
    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "configs" / "workload.yaml")
    mixes: dict[str, Any] = cfg["mixes"]

    if args.mix == "all":
        targets = list(mixes.keys())
    elif args.mix in mixes:
        targets = [args.mix]
    else:
        valid = ", ".join([*mixes.keys(), "all"])
        raise SystemExit(f"Unknown mix {args.mix!r}. Choose from: {valid}")

    ds_cfg = cfg["datasets"]
    med_cfg = cfg["medium_filter"]
    faq_pool = load_faq_pool(ds_cfg["faq"]["name"], ds_cfg["faq"]["splits"])
    medium_pool = load_medium_pool(
        dataset_name=ds_cfg["medium"]["name"],
        splits=ds_cfg["medium"]["splits"],
        categories=med_cfg["categories"],
        empty_context_only=bool(med_cfg["empty_context_only"]),
        max_prompt_chars=int(med_cfg["max_prompt_chars"]),
    )
    hard_pool = load_hard_pool(
        dataset_name=ds_cfg["hard"]["name"],
        config_name=ds_cfg["hard"]["config"],
        splits=ds_cfg["hard"]["splits"],
    )

    output_dir = root / cfg["output_dir"]
    summaries: list[dict[str, Any]] = []
    for mix_name in targets:
        records, summary = generate_workload(
            mix_name=mix_name,
            cfg=cfg,
            faq_pool=faq_pool,
            medium_pool=medium_pool,
            hard_pool=hard_pool,
        )
        save_workload(records, summary, output_dir, mix_name)
        summaries.append(summary)

    print_summary_table(summaries)


if __name__ == "__main__":
    main()
