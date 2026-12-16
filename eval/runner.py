import argparse
import json
import os
import time
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
import yaml
from dotenv import load_dotenv


def load_yaml(path: Path) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_gateway_key(env_path: Path) -> str:
    """Read the first gateway API key from GATEWAY_API_KEYS in .env or environment."""
    load_dotenv(env_path, override=False)
    raw = os.environ.get("GATEWAY_API_KEYS", "")
    keys = [item.strip() for item in raw.split(",") if item.strip()]
    if not keys:
        raise RuntimeError("GATEWAY_API_KEYS is not configured")
    return keys[0]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load JSONL rows from disk."""
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_completed_ids(results_path: Path) -> set[str]:
    """Return request_ids already recorded with status ok."""
    return {
        str(row["request_id"])
        for row in load_jsonl(results_path)
        if row.get("status") == "ok"
    }


def _parse_retry_after(raw: str | None, default_wait_s: float) -> float:
    if not raw:
        return default_wait_s
    try:
        value = float(raw.strip())
    except ValueError:
        return default_wait_s
    return value if value >= 0.0 else default_wait_s


def classify_status(content: str, finish_reason: str | None) -> str:
    """Classify response status as ok, empty, or truncated."""
    if not content.strip():
        return "empty"
    if finish_reason == "length":
        return "truncated"
    return "ok"


class RatePacer:
    """Sliding one-minute window pacer enforcing RPM and TPM caps."""

    def __init__(
        self,
        rpm: int,
        tpm: int,
        window_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        """Initialize the sliding-window pacer."""
        self.rpm = rpm
        self.tpm = tpm
        self.window_s = window_s
        self.clock = clock
        self.sleeper = sleeper
        self._events: deque[tuple[float, int]] = deque()

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_s
        while self._events and self._events[0][0] <= cutoff:
            self._events.popleft()

    def wait_if_needed(self) -> None:
        """Sleep until sending another request stays within RPM and TPM."""
        while True:
            now = self.clock()
            self._prune(now)
            used_tokens = sum(tokens for _, tokens in self._events)
            over_rpm = self.rpm > 0 and len(self._events) >= self.rpm
            over_tpm = self.tpm > 0 and used_tokens >= self.tpm
            if not (over_rpm or over_tpm):
                return
            wait_s = max(0.01, (self._events[0][0] + self.window_s) - now)
            self.sleeper(wait_s)

    def record(self, tokens: int) -> None:
        """Record a completed request and its token count in the window."""
        now = self.clock()
        self._prune(now)
        self._events.append((now, max(0, tokens)))


def _send_with_retries(
    client: httpx.Client,
    headers: dict[str, str],
    payload: dict[str, Any],
    pacer: RatePacer,
    retry_limit: int,
    default_retry_wait_s: float,
    sleeper: Callable[[float], None],
) -> tuple[int, dict[str, Any] | None, float, str | None]:
    last_error: str | None = None
    for attempt in range(retry_limit + 1):
        pacer.wait_if_needed()
        start = time.perf_counter()
        try:
            response = client.post("/v1/chat/completions", json=payload, headers=headers)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
        except httpx.HTTPError as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            pacer.record(0)
            last_error = str(exc)
            return 0, None, elapsed_ms, last_error

        if response.status_code == 429:
            pacer.record(0)
            if attempt < retry_limit:
                wait_s = _parse_retry_after(
                    response.headers.get("Retry-After"), default_retry_wait_s
                )
                sleeper(wait_s)
                continue
            return 429, None, elapsed_ms, "Rate limit retries exhausted"

        try:
            data = response.json()
        except ValueError:
            data = None

        if response.status_code >= 400:
            pacer.record(0)
            detail = (
                data.get("detail") if isinstance(data, dict) else response.text
            )
            return response.status_code, data, elapsed_ms, str(detail)

        usage = data.get("usage") if isinstance(data, dict) else None
        total_tokens = (
            int(usage.get("total_tokens", 0)) if isinstance(usage, dict) else 0
        )
        pacer.record(total_tokens)
        return response.status_code, data, elapsed_ms, None

    return 429, None, 0.0, last_error or "Rate limit retries exhausted"


def _build_record(
    item: dict[str, Any],
    model: str,
    status_code: int,
    data: dict[str, Any] | None,
    elapsed_ms: float,
    error_detail: str | None,
) -> dict[str, Any]:
    timestamp = datetime.now(timezone.utc).isoformat()
    if status_code != 200 or not isinstance(data, dict):
        return {
            "request_id": item["request_id"],
            "kind": item["kind"],
            "model": model,
            "route": str((data or {}).get("route") or "unknown"),
            "routed_to": str((data or {}).get("routed_to") or model),
            "route_reason": str((data or {}).get("route_reason") or ""),
            "cache_status": str((data or {}).get("cache_status") or "unknown"),
            "status": "error",
            "finish_reason": None,
            "content": error_detail or "",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_usd": 0.0,
            "latency_ms": round(elapsed_ms, 2),
            "similarity": None,
            "timestamp": timestamp,
        }

    choices = data.get("choices") or [{}]
    first_choice = choices[0] if choices else {}
    message = first_choice.get("message") or {}
    content = str(message.get("content") or "")
    finish_reason = first_choice.get("finish_reason")
    usage = data.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", 0))
    raw_similarity = data.get("similarity")
    similarity = float(raw_similarity) if raw_similarity is not None else None

    return {
        "request_id": item["request_id"],
        "kind": item["kind"],
        "model": model,
        "route": str(data.get("route") or "unknown"),
        "routed_to": str(data.get("routed_to") or model),
        "route_reason": str(data.get("route_reason") or ""),
        "cache_status": str(data.get("cache_status") or "unknown"),
        "status": classify_status(content, finish_reason),
        "finish_reason": finish_reason,
        "content": content,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": float(data.get("cost_usd", 0.0)),
        "latency_ms": round(elapsed_ms, 2),
        "similarity": similarity,
        "timestamp": timestamp,
    }


def check_cache_freshness(
    client: httpx.Client,
    headers: dict[str, str],
    allow_warm_cache: bool = False,
) -> bool:
    """Verify gateway /stats reports zero prior requests unless warm cache is allowed."""
    resp = client.get("/stats", headers=headers)
    if resp.status_code != 200:
        raise RuntimeError(
            f"Failed to check gateway freshness via GET /stats (HTTP {resp.status_code})."
        )
    data = resp.json()
    total_requests = int(data.get("total_requests", 0))
    if total_requests != 0:
        if not allow_warm_cache:
            raise RuntimeError(
                f"Gateway /stats reports total_requests={total_requests} != 0 "
                "(cache/store is not fresh). Restart with clean data/*.db or pass --allow-warm-cache."
            )
        return True
    return False


def summarize_results(
    rows: list[dict[str, Any]],
    model: str,
    run_name: str,
    warm_cache: bool = False,
) -> dict[str, Any]:
    """Compute status counts, per-kind token averages, total cost, and latency."""
    # Deduplicate by request_id keeping the latest entry when summarizing resumed runs.
    latest_by_id = {str(row["request_id"]): row for row in rows}
    deduped = list(latest_by_id.values())

    status_counts = Counter(str(row["status"]) for row in deduped)
    by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in deduped:
        by_kind[str(row["kind"])].append(row)

    avg_tokens_by_kind: dict[str, dict[str, float | int]] = {}
    for kind, items in sorted(by_kind.items()):
        count = len(items)
        avg_tokens_by_kind[kind] = {
            "count": count,
            "avg_prompt_tokens": round(
                sum(int(r["prompt_tokens"]) for r in items) / count, 2
            ),
            "avg_completion_tokens": round(
                sum(int(r["completion_tokens"]) for r in items) / count, 2
            ),
        }

    total_prompt = sum(int(r["prompt_tokens"]) for r in deduped)
    total_completion = sum(int(r["completion_tokens"]) for r in deduped)
    total_cost = sum(float(r["cost_usd"]) for r in deduped)
    avg_latency = (
        round(sum(float(r["latency_ms"]) for r in deduped) / len(deduped), 2)
        if deduped
        else 0.0
    )

    summary: dict[str, Any] = {
        "run_name": run_name,
        "model": model,
        "total_requests": len(deduped),
        "counts_by_status": dict(status_counts),
        "avg_tokens_by_kind": avg_tokens_by_kind,
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "total_tokens": total_prompt + total_completion,
        "total_cost_usd": round(total_cost, 6),
        "avg_latency_ms": avg_latency,
    }
    if warm_cache:
        summary["warm_cache"] = True
    return summary


def print_summary(summary: dict[str, Any]) -> None:
    """Print final experiment run statistics."""
    print(f"\nRun summary ({summary['run_name']} | {summary['model']}):")
    print(f"  Requests: {summary['total_requests']}")
    print(f"  Status counts: {summary['counts_by_status']}")
    print("  Avg tokens by kind:")
    for kind, stats in summary["avg_tokens_by_kind"].items():
        print(
            f"    {kind} (n={stats['count']}): "
            f"prompt={stats['avg_prompt_tokens']}, "
            f"completion={stats['avg_completion_tokens']}"
        )
    print(
        f"  Total tokens: {summary['total_tokens']} "
        f"(prompt={summary['total_prompt_tokens']}, "
        f"completion={summary['total_completion_tokens']})"
    )
    print(f"  Total cost (list price USD): ${summary['total_cost_usd']:.6f}")
    print(f"  Average latency (ms): {summary['avg_latency_ms']:.2f}")


def run_experiment(
    workload_path: Path,
    model: str,
    out_name: str,
    cfg: dict[str, Any],
    api_key: str,
    results_dir: Path,
    limit: int | None = None,
    max_tokens_per_run: int | None = None,
    cache_bypass: bool = False,
    verify_fresh_cache: bool = False,
    allow_warm_cache: bool = False,
    transport: httpx.BaseTransport | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Execute a workload against the gateway with pacing, retries, and resume."""
    records = load_jsonl(workload_path)
    if limit is not None:
        records = records[:limit]

    results_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = results_dir / f"{out_name}.jsonl"
    summary_path = results_dir / f"{out_name}.summary.json"

    completed_ids = load_completed_ids(jsonl_path)
    pending = [row for row in records if str(row["request_id"]) not in completed_ids]

    limits = cfg["model_limits"][model]
    pacer = RatePacer(
        rpm=int(limits["rpm"]),
        tpm=int(limits["tpm"]),
        clock=clock,
        sleeper=sleeper,
    )
    max_tokens_by_kind: dict[str, int] = cfg["max_tokens_by_kind"]
    retry_limit = int(cfg["retry_limit"])
    default_retry_wait_s = float(cfg["default_retry_wait_s"])
    progress_every = int(cfg.get("progress_every", 10))
    gateway_url = str(cfg["gateway_url"]).rstrip("/")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if cache_bypass:
        headers["X-Cache-Bypass"] = "true"

    session_tokens = 0
    session_cost = 0.0
    total_target = len(records)
    done_count = len(completed_ids & {str(r["request_id"]) for r in records})
    warm_cache_used = False

    with httpx.Client(
        base_url=gateway_url, timeout=120.0, transport=transport
    ) as client:
        if verify_fresh_cache:
            warm_cache_used = check_cache_freshness(
                client=client,
                headers={"Authorization": f"Bearer {api_key}"},
                allow_warm_cache=allow_warm_cache,
            )
        with jsonl_path.open("a", encoding="utf-8") as out_fh:
            for item in pending:
                if (
                    max_tokens_per_run is not None
                    and session_tokens >= max_tokens_per_run
                ):
                    print(
                        f"Reached --max-tokens-per-run ({session_tokens}/{max_tokens_per_run}). "
                        f"Stopping cleanly; resume with --out {out_name}."
                    )
                    break

                kind = str(item["kind"])
                payload = {
                    "model": model,
                    "messages": [{"role": "user", "content": str(item["prompt"])}],
                    "max_tokens": int(max_tokens_by_kind[kind]),
                }
                status_code, data, elapsed_ms, error_detail = _send_with_retries(
                    client=client,
                    headers=headers,
                    payload=payload,
                    pacer=pacer,
                    retry_limit=retry_limit,
                    default_retry_wait_s=default_retry_wait_s,
                    sleeper=sleeper,
                )
                record = _build_record(
                    item=item,
                    model=model,
                    status_code=status_code,
                    data=data,
                    elapsed_ms=elapsed_ms,
                    error_detail=error_detail,
                )
                out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_fh.flush()

                session_tokens += record["prompt_tokens"] + record["completion_tokens"]
                session_cost += record["cost_usd"]
                done_count += 1

                if progress_every > 0 and done_count % progress_every == 0:
                    print(
                        f"Progress: {done_count}/{total_target} | "
                        f"tokens={session_tokens} | cost=${session_cost:.6f}"
                    )

    all_rows = load_jsonl(jsonl_path)
    summary = summarize_results(
        all_rows,
        model=model,
        run_name=out_name,
        warm_cache=warm_cache_used,
    )
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    print_summary(summary)
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a workload against the LLM gateway.")
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-tokens-per-run", type=int, default=None)
    parser.add_argument("--cache-bypass", action="store_true")
    parser.add_argument("--allow-warm-cache", action="store_true")
    parser.add_argument("--api-key", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    """Load config, API key, and workload, then execute the experiment run."""
    args = _parse_args()
    root = Path(__file__).resolve().parent.parent
    cfg = load_yaml(root / "configs" / "runner.yaml")

    if args.model not in cfg["model_limits"]:
        allowed = ", ".join(sorted(cfg["model_limits"].keys()))
        raise SystemExit(f"Model {args.model!r} missing from runner.yaml. Choose: {allowed}")

    api_key = args.api_key or load_gateway_key(root / ".env")
    workload_path = (
        args.workload if args.workload.is_absolute() else root / args.workload
    )
    results_dir = root / str(cfg["results_dir"])

    try:
        run_experiment(
            workload_path=workload_path,
            model=args.model,
            out_name=args.out,
            cfg=cfg,
            api_key=api_key,
            results_dir=results_dir,
            limit=args.limit,
            max_tokens_per_run=args.max_tokens_per_run,
            cache_bypass=args.cache_bypass,
            verify_fresh_cache=not args.cache_bypass,
            allow_warm_cache=args.allow_warm_cache,
        )
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
