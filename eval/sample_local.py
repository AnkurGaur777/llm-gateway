import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.runner import (
    RatePacer,
    classify_status,
    load_gateway_key,
    load_jsonl,
    load_yaml,
)


def load_completed_samples(path: Path) -> set[tuple[str, int]]:
    """Return (request_id, sample_index) pairs already recorded with status ok."""
    return {
        (str(row["request_id"]), int(row["sample_index"]))
        for row in load_jsonl(path)
        if row.get("status") == "ok" and "sample_index" in row
    }


def _send_sample(
    client: httpx.Client,
    headers: dict[str, str],
    payload: dict[str, Any],
    pacer: RatePacer,
) -> tuple[int, dict[str, Any] | None, float, str | None]:
    pacer.wait_if_needed()
    start = time.perf_counter()
    try:
        response = client.post("/v1/chat/completions", json=payload, headers=headers)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
    except httpx.HTTPError as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        pacer.record(0)
        return 0, None, elapsed_ms, str(exc)

    try:
        data = response.json()
    except ValueError:
        data = None

    if response.status_code >= 400:
        pacer.record(0)
        detail = data.get("detail") if isinstance(data, dict) else response.text
        return response.status_code, data, elapsed_ms, str(detail)

    usage = data.get("usage") if isinstance(data, dict) else None
    total_tokens = int(usage.get("total_tokens", 0)) if isinstance(usage, dict) else 0
    pacer.record(total_tokens)
    return response.status_code, data, elapsed_ms, None


def _build_sample_record(
    req_id: str,
    sample_index: int,
    kind: str,
    model: str,
    status_code: int,
    data: dict[str, Any] | None,
    elapsed_ms: float,
    error_detail: str | None,
) -> dict[str, Any]:
    timestamp = datetime.now(timezone.utc).isoformat()
    if status_code != 200 or not isinstance(data, dict):
        return {
            "request_id": req_id,
            "sample_index": sample_index,
            "kind": kind,
            "model": model,
            "content": error_detail or "",
            "status": "error",
            "finish_reason": None,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "latency_ms": round(elapsed_ms, 2),
            "timestamp": timestamp,
        }

    choices = data.get("choices") or [{}]
    first_choice = choices[0] if choices else {}
    message = first_choice.get("message") or {}
    content = str(message.get("content") or "")
    finish_reason = first_choice.get("finish_reason")
    usage = data.get("usage") or {}

    return {
        "request_id": req_id,
        "sample_index": sample_index,
        "kind": kind,
        "model": model,
        "content": content,
        "status": classify_status(content, finish_reason),
        "finish_reason": finish_reason,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "latency_ms": round(elapsed_ms, 2),
        "timestamp": timestamp,
    }


def collect_local_samples(
    workload_path: Path,
    kind: str,
    samples: int,
    temperature: float,
    out_name: str,
    runner_cfg: dict[str, Any],
    model: str,
    api_key: str,
    results_dir: Path,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Collect repeated local-model samples for a workload kind via the gateway."""
    rows = [row for row in load_jsonl(workload_path) if row.get("kind") == kind]
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"{out_name}.jsonl"
    completed = load_completed_samples(out_path)

    limits = runner_cfg["model_limits"][model]
    pacer = RatePacer(rpm=int(limits["rpm"]), tpm=int(limits["tpm"]))
    max_tokens = int(runner_cfg["max_tokens_by_kind"][kind])
    progress_every = int(runner_cfg.get("progress_every", 10))
    gateway_url = str(runner_cfg["gateway_url"]).rstrip("/")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "X-Cache-Bypass": "true",
    }

    pending = [
        (row, idx)
        for row in rows
        for idx in range(samples)
        if (str(row["request_id"]), idx) not in completed
    ]
    total_calls = len(rows) * samples
    done = len(completed & {(str(r["request_id"]), i) for r in rows for i in range(samples)})

    with (
        httpx.Client(
            base_url=gateway_url, timeout=120.0, transport=transport
        ) as client,
        out_path.open("a", encoding="utf-8") as fh,
    ):
        for row, sample_idx in pending:
            req_id = str(row["request_id"])
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": str(row["prompt"])}],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            code, data, elapsed_ms, err = _send_sample(
                client, headers, payload, pacer
            )
            record = _build_sample_record(
                req_id=req_id,
                sample_index=sample_idx,
                kind=kind,
                model=model,
                status_code=code,
                data=data,
                elapsed_ms=elapsed_ms,
                error_detail=err,
            )
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()

            done += 1
            if progress_every > 0 and done % progress_every == 0:
                print(f"Progress: {done}/{total_calls} sample calls")

    all_rows = load_jsonl(out_path)
    latest = {(str(r["request_id"]), int(r["sample_index"])): r for r in all_rows}
    status_counts = Counter(str(r["status"]) for r in latest.values())
    total_tokens = sum(
        int(r["prompt_tokens"]) + int(r["completion_tokens"])
        for r in latest.values()
    )
    avg_latency = (
        round(
            sum(float(r["latency_ms"]) for r in latest.values()) / len(latest), 2
        )
        if latest
        else 0.0
    )
    summary = {
        "out_name": out_name,
        "kind": kind,
        "model": model,
        "temperature": temperature,
        "samples_per_request": samples,
        "unique_requests": len(rows),
        "recorded_samples": len(latest),
        "counts_by_status": dict(status_counts),
        "total_tokens": total_tokens,
        "avg_latency_ms": avg_latency,
    }
    print(
        f"Completed {len(latest)} samples across {len(rows)} '{kind}' requests | "
        f"statuses={dict(status_counts)} | total_tokens={total_tokens} | "
        f"avg_latency_ms={avg_latency:.2f}"
    )
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect local-model samples for cascade evaluation."
    )
    parser.add_argument(
        "--workload",
        type=Path,
        default=Path("data/workloads/default.sample500.jsonl"),
    )
    parser.add_argument("--kind", type=str, default="hard")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--out", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    """Load configs and collect local samples through the running gateway."""
    args = _parse_args()
    settings_cfg = load_yaml(_ROOT / "configs" / "settings.yaml")
    runner_cfg = load_yaml(_ROOT / "configs" / "runner.yaml")
    api_key = load_gateway_key(_ROOT / ".env")

    workload_path = (
        args.workload if args.workload.is_absolute() else _ROOT / args.workload
    )
    model = str(settings_cfg["cascade"]["local_model"])
    results_dir = _ROOT / str(runner_cfg["results_dir"])

    collect_local_samples(
        workload_path=workload_path,
        kind=args.kind,
        samples=args.samples,
        temperature=args.temperature,
        out_name=args.out,
        runner_cfg=runner_cfg,
        model=model,
        api_key=api_key,
        results_dir=results_dir,
    )


if __name__ == "__main__":
    main()
