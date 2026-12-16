import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.judge_client import GeminiJudgeClient, JudgeClientError, JudgeResponse
from eval.make_sample import stratified_sample
from gateway.config import Settings, load_settings

ORDERS = ("cand_first", "ref_first")


class JudgeClientProtocol(Protocol):
    """Protocol for synchronous JSON judge clients."""

    def generate_json(self, prompt: str) -> JudgeResponse:
        """Evaluate a blind comparison prompt and return JSON text plus usage."""
        ...


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load JSONL records from disk."""
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _index_latest(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        latest[str(row["request_id"])] = row
    return latest


def prepare_judge_sample(
    workload_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    reference_rows: list[dict[str, Any]],
    kinds: list[str],
    sample_size: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Join workload and both runs on ok rows in chosen kinds and draw stratified sample."""
    allowed_kinds = set(kinds)
    cand_by_id = _index_latest(candidate_rows)
    ref_by_id = _index_latest(reference_rows)

    eligible: list[dict[str, Any]] = []
    for row in workload_rows:
        req_id = str(row["request_id"])
        kind = str(row["kind"])
        if kind not in allowed_kinds:
            continue
        cand = cand_by_id.get(req_id)
        ref = ref_by_id.get(req_id)
        if (
            cand is not None
            and ref is not None
            and cand.get("status") == "ok"
            and ref.get("status") == "ok"
            and str(cand.get("content") or "").strip()
            and str(ref.get("content") or "").strip()
        ):
            eligible.append(
                {
                    "request_id": req_id,
                    "kind": kind,
                    "prompt": str(row["prompt"]),
                    "candidate_answer": str(cand["content"]),
                    "reference_answer": str(ref["content"]),
                }
            )

    if not eligible:
        return []
    if len(eligible) <= sample_size:
        return eligible
    return stratified_sample(eligible, sample_size, seed)


def build_judge_prompt(
    user_prompt: str, answer_1: str, answer_2: str
) -> str:
    """Build a blind pairwise evaluation prompt asking for JSON output."""
    return (
        "You are evaluating two assistant answers to a user request.\n"
        "Decide which answer better serves the user: prioritize correctness first, "
        "then helpfulness and directness. Ignore answer length and formatting.\n"
        'Return only valid JSON: {"winner": "1" | "2" | "tie", '
        '"reason": "<one short sentence>"}.\n\n'
        f"User request:\n{user_prompt}\n\n"
        f"Answer 1:\n{answer_1}\n\n"
        f"Answer 2:\n{answer_2}\n"
    )


def parse_judge_verdict(raw_text: str) -> tuple[str, str]:
    """Parse JSON judge response into winner ('1', '2', or 'tie') and reason."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()

    try:
        parsed = json.loads(cleaned)
    except ValueError as exc:
        raise JudgeClientError(f"Judge returned invalid JSON: {raw_text!r}") from exc

    winner = str(parsed.get("winner", "")).strip().lower()
    if winner not in {"1", "2", "tie"}:
        raise JudgeClientError(f"Invalid judge winner value: {winner!r}")
    reason = str(parsed.get("reason", "")).strip()
    return winner, reason


def map_order_winner(raw_winner: str, order: str) -> str:
    """Map raw position winner ('1', '2', 'tie') to 'candidate', 'reference', or 'tie'."""
    if raw_winner == "tie":
        return "tie"
    if order == "cand_first":
        return "candidate" if raw_winner == "1" else "reference"
    if order == "ref_first":
        return "reference" if raw_winner == "1" else "candidate"
    raise ValueError(f"Unknown order: {order}")


def combine_verdicts(cand_first_verdict: str, ref_first_verdict: str) -> str:
    """Combine both order verdicts: win only on agreement, otherwise tie."""
    if cand_first_verdict == "candidate" and ref_first_verdict == "candidate":
        return "candidate_win"
    if cand_first_verdict == "reference" and ref_first_verdict == "reference":
        return "reference_win"
    return "tie"


def bootstrap_retention_ci(
    retentions: list[float], n_resamples: int, seed: int
) -> tuple[float, float]:
    """Compute paired 95% bootstrap CI for quality retention."""
    if not retentions:
        return 0.0, 0.0
    arr = np.asarray(retentions, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[indices].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return round(float(low), 6), round(float(high), 6)


def _summarize_group(
    pair_rows: list[dict[str, Any]],
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    total = len(pair_rows)
    counts = Counter(row["combined_verdict"] for row in pair_rows)
    cand_wins = counts["candidate_win"]
    ties = counts["tie"]
    ref_wins = counts["reference_win"]

    retention_flags = [
        1.0 if row["combined_verdict"] in ("candidate_win", "tie") else 0.0
        for row in pair_rows
    ]
    retention = round(sum(retention_flags) / total, 6) if total else 0.0
    ci_low, ci_high = bootstrap_retention_ci(retention_flags, n_resamples, seed)

    consistent = sum(1 for row in pair_rows if row["position_consistent"])
    pos1_cand_first = sum(
        1 for row in pair_rows if row["cand_first_raw"] == "1"
    )
    pos1_ref_first = sum(
        1 for row in pair_rows if row["ref_first_raw"] == "1"
    )
    mean_cand_len = (
        round(sum(row["cand_chars"] for row in pair_rows) / total, 2)
        if total
        else 0.0
    )
    mean_ref_len = (
        round(sum(row["ref_chars"] for row in pair_rows) / total, 2)
        if total
        else 0.0
    )

    return {
        "pairs": total,
        "candidate_wins": cand_wins,
        "ties": ties,
        "reference_wins": ref_wins,
        "quality_retention": retention,
        "quality_retention_ci_low": ci_low,
        "quality_retention_ci_high": ci_high,
        "position_consistency_rate": round(consistent / total, 6) if total else 0.0,
        "pos1_rate_cand_first": round(pos1_cand_first / total, 6) if total else 0.0,
        "pos1_rate_ref_first": round(pos1_ref_first / total, 6) if total else 0.0,
        "mean_candidate_chars": mean_cand_len,
        "mean_reference_chars": mean_ref_len,
    }


def build_human_sample(
    pairs: list[dict[str, Any]],
    human_sample_size: int,
    seed: int,
) -> tuple[list[dict[str, str]], dict[str, dict[str, str]]]:
    """Draw a blind randomized human-evaluation subset and its answer key."""
    if not pairs or human_sample_size <= 0:
        return [], {}

    rng = random.Random(seed)
    chosen = (
        list(pairs)
        if human_sample_size >= len(pairs)
        else rng.sample(pairs, human_sample_size)
    )
    rows: list[dict[str, str]] = []
    key: dict[str, dict[str, str]] = {}

    for pair in chosen:
        req_id = str(pair["request_id"])
        if rng.random() < 0.5:
            ans_a = pair["candidate_answer"]
            ans_b = pair["reference_answer"]
            mapping = {"a": "candidate", "b": "reference"}
        else:
            ans_a = pair["reference_answer"]
            ans_b = pair["candidate_answer"]
            mapping = {"a": "reference", "b": "candidate"}

        rows.append(
            {
                "request_id": req_id,
                "kind": str(pair["kind"]),
                "prompt": str(pair["prompt"]),
                "answer_a": str(ans_a),
                "answer_b": str(ans_b),
                "human_verdict": "",
            }
        )
        key[req_id] = {"kind": str(pair["kind"]), **mapping}

    return rows, key


def save_human_sample(
    rows: list[dict[str, str]],
    key: dict[str, dict[str, str]],
    results_dir: Path,
    out_name: str,
) -> tuple[Path, Path]:
    """Write blind human evaluation CSV and separate answer key JSON."""
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / f"{out_name}.human_sample.csv"
    key_path = results_dir / f"{out_name}.human_key.json"

    fields = ["request_id", "kind", "prompt", "answer_a", "answer_b", "human_verdict"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    with key_path.open("w", encoding="utf-8") as fh:
        json.dump(key, fh, indent=2)
        fh.write("\n")

    return csv_path, key_path


def run_judge(
    sample_pairs: list[dict[str, Any]],
    out_name: str,
    results_dir: Path,
    daily_call_budget: int,
    yes: bool,
    client: JudgeClientProtocol | None = None,
    seed: int = 42,
    human_sample_size: int = 30,
    bootstrap_resamples: int = 1000,
    candidate_run: str = "e2e_router",
    reference_run: str = "baseline_a_strong",
    skip_human_sample: bool = False,
) -> dict[str, Any] | None:
    """Run resumable blind pairwise judging with --yes and daily budget guards."""
    results_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = results_dir / f"{out_name}.jsonl"
    json_path = results_dir / f"{out_name}.json"

    existing_rows = load_jsonl(jsonl_path)
    recorded: dict[tuple[str, str], dict[str, Any]] = {
        (str(r["request_id"]), str(r["order"])): r for r in existing_rows
    }

    pending_calls: list[tuple[dict[str, Any], str, str]] = []
    for pair in sample_pairs:
        req_id = str(pair["request_id"])
        for order in ORDERS:
            if (req_id, order) in recorded:
                continue
            if order == "cand_first":
                ans1, ans2 = pair["candidate_answer"], pair["reference_answer"]
            else:
                ans1, ans2 = pair["reference_answer"], pair["candidate_answer"]
            prompt = build_judge_prompt(pair["prompt"], ans1, ans2)
            pending_calls.append((pair, order, prompt))

    est_input_tokens = sum(max(1, len(p) // 4) for _, _, p in pending_calls)
    print(
        f"Pairs in sample: {len(sample_pairs)} | "
        f"Pending judge calls (2 per pair): {len(pending_calls)} | "
        f"Estimated input tokens: {est_input_tokens} | "
        f"Daily call budget: {daily_call_budget}"
    )

    if not yes:
        print("Dry run preview complete. Re-run with --yes to execute calls.")
        return None

    if len(pending_calls) > daily_call_budget:
        raise RuntimeError(
            f"Pending calls ({len(pending_calls)}) exceed daily_call_budget "
            f"({daily_call_budget}). Resume on another day or lower sample_size."
        )

    if pending_calls and client is None:
        raise RuntimeError("Judge client is required to execute pending calls")

    calls_made = 0
    with jsonl_path.open("a", encoding="utf-8") as fh:
        for pair, order, prompt in pending_calls:
            resp = client.generate_json(prompt)
            raw_winner, reason = parse_judge_verdict(resp.text)
            mapped = map_order_winner(raw_winner, order)
            row = {
                "request_id": pair["request_id"],
                "kind": pair["kind"],
                "order": order,
                "raw_winner": raw_winner,
                "mapped_verdict": mapped,
                "reason": reason,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "total_tokens": resp.total_tokens,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            recorded[(str(pair["request_id"]), order)] = row
            calls_made += 1

    pair_results: list[dict[str, Any]] = []
    for pair in sample_pairs:
        req_id = str(pair["request_id"])
        r1 = recorded[(req_id, "cand_first")]
        r2 = recorded[(req_id, "ref_first")]
        combined = combine_verdicts(r1["mapped_verdict"], r2["mapped_verdict"])
        pair_results.append(
            {
                "request_id": req_id,
                "kind": pair["kind"],
                "cand_first_raw": r1["raw_winner"],
                "ref_first_raw": r2["raw_winner"],
                "cand_first_mapped": r1["mapped_verdict"],
                "ref_first_mapped": r2["mapped_verdict"],
                "combined_verdict": combined,
                "position_consistent": r1["mapped_verdict"] == r2["mapped_verdict"],
                "cand_chars": len(pair["candidate_answer"]),
                "ref_chars": len(pair["reference_answer"]),
            }
        )

    by_kind_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in pair_results:
        by_kind_groups[str(item["kind"])].append(item)

    by_kind = {
        kind: _summarize_group(items, bootstrap_resamples, seed)
        for kind, items in sorted(by_kind_groups.items())
    }
    overall = _summarize_group(pair_results, bootstrap_resamples, seed)

    all_call_rows = list(recorded.values())
    total_prompt = sum(int(r["prompt_tokens"]) for r in all_call_rows)
    total_completion = sum(int(r["completion_tokens"]) for r in all_call_rows)

    if not skip_human_sample:
        human_rows, human_key = build_human_sample(
            sample_pairs, human_sample_size, seed
        )
        save_human_sample(human_rows, human_key, results_dir, out_name)

    report = {
        "out_name": out_name,
        "candidate_run": candidate_run,
        "reference_run": reference_run,
        "calls_made_this_run": calls_made,
        "total_calls_recorded": len(all_call_rows),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "total_tokens": total_prompt + total_completion,
        "by_kind": by_kind,
        "overall": overall,
        "pairs": pair_results,
    }
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")

    print_judge_report(report)
    return report


def print_judge_report(report: dict[str, Any]) -> None:
    """Print per-kind and overall LLM-judge metrics table."""
    table_rows = [
        {"scope": kind, **metrics}
        for kind, metrics in report["by_kind"].items()
    ]
    table_rows.append({"scope": "overall", **report["overall"]})
    print()
    print(pd.DataFrame(table_rows).to_string(index=False))
    print(
        f"\nCalls made now: {report['calls_made_this_run']} | "
        f"Total calls recorded: {report['total_calls_recorded']} | "
        f"Total tokens: {report['total_tokens']}"
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run blind pairwise Gemini LLM-as-judge evaluation."
    )
    parser.add_argument(
        "--workload",
        type=Path,
        default=Path("data/workloads/default.sample500.jsonl"),
    )
    parser.add_argument("--candidate-run", type=str, default="e2e_router")
    parser.add_argument("--reference-run", type=str, default="baseline_a_strong")
    parser.add_argument("--kinds", nargs="+", default=["faq", "medium"])
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--skip-human-sample", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Load config, prepare blind pairs, and execute Gemini judging when confirmed."""
    args = _parse_args()
    cfg: Settings = load_settings()
    judge_cfg = cfg.judge

    workload_path = (
        args.workload if args.workload.is_absolute() else cfg.root_dir / args.workload
    )
    cand_path = judge_cfg.runs_dir / f"{args.candidate_run}.jsonl"
    ref_path = judge_cfg.runs_dir / f"{args.reference_run}.jsonl"
    for path in (workload_path, cand_path, ref_path):
        if not path.exists():
            raise SystemExit(f"Required file not found: {path}")

    seed = int(load_settings_seed(cfg.root_dir / "configs" / "settings.yaml"))
    sample_pairs = prepare_judge_sample(
        workload_rows=load_jsonl(workload_path),
        candidate_rows=load_jsonl(cand_path),
        reference_rows=load_jsonl(ref_path),
        kinds=args.kinds,
        sample_size=judge_cfg.sample_size,
        seed=seed,
    )
    if not sample_pairs:
        raise SystemExit("No overlapping ok pairs found for the requested kinds.")

    client = (
        GeminiJudgeClient(
            api_key=cfg.gemini_api_key,
            model=judge_cfg.model,
            temperature=judge_cfg.temperature,
            max_output_tokens=judge_cfg.max_output_tokens,
            rpm=judge_cfg.rpm,
        )
        if args.yes
        else None
    )

    try:
        run_judge(
            sample_pairs=sample_pairs,
            out_name=args.out,
            results_dir=judge_cfg.results_dir,
            daily_call_budget=judge_cfg.daily_call_budget,
            yes=args.yes,
            client=client,
            seed=seed,
            human_sample_size=judge_cfg.human_sample_size,
            bootstrap_resamples=judge_cfg.bootstrap_resamples,
            candidate_run=args.candidate_run,
            reference_run=args.reference_run,
            skip_human_sample=args.skip_human_sample,
        )
    except (RuntimeError, JudgeClientError) as exc:
        raise SystemExit(str(exc)) from exc


def load_settings_seed(path: Path) -> int:
    """Read top-level seed from configs/settings.yaml."""
    import yaml

    with path.open("r", encoding="utf-8") as fh:
        return int(yaml.safe_load(fh)["seed"])


if __name__ == "__main__":
    main()
