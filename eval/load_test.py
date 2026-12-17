import argparse
import asyncio
import csv
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

try:
    import psutil
except ImportError:
    psutil = None

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.score import percentile

SCENARIOS = ("hosted_miss", "exact_hit", "auto_router")
RELATIVE_NOTE = (
    "Load generator, stub and gateway share one PC; "
    "numbers are relative overhead and not absolute capacity."
)
AUTO_ROUTER_NOTE = (
    "router.active is 'embedding' (data/router_model.joblib); "
    "ollama_base_url points to a second local stub so locally routed requests succeed "
    "without Ollama while local_share measures the fraction with route == 'local'."
)

_CSV_FIELDS = [
    "scenario",
    "concurrency",
    "stub_delay_ms",
    "requests",
    "throughput_rps",
    "p50_ms",
    "p95_ms",
    "p99_ms",
    "mean_ms",
    "baseline_p50_ms",
    "baseline_p95_ms",
    "baseline_throughput_rps",
    "overhead_p50_ms",
    "overhead_p95_ms",
    "error_count",
    "error_rate",
    "local_share",
    "peak_rss_mb",
    "mean_cpu_pct",
]

_FAQ_TEMPLATES = (
    "Why is my card payment still pending",
    "How do I activate my new debit card",
    "My card has not arrived in the post yet",
    "Can I change the PIN on my physical card",
    "Why was my bank transfer declined today",
    "How long does an international wire transfer take",
    "I think I lost my card while travelling",
    "How do I link a spare card to my account",
    "What exchange rate is applied to euro purchases",
    "Why is there an extra fee on my statement",
    "How do I top up my balance by card",
    "Can I order a replacement virtual card",
)


def parse_int_list(raw: str) -> list[int]:
    """Parse a comma-separated list of positive integers."""
    values = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if not values or any(v <= 0 for v in values):
        raise ValueError(f"Expected positive integers, got: {raw!r}")
    return values


def parse_float_list(raw: str) -> list[float]:
    """Parse a comma-separated list of non-negative floats."""
    values = [float(item.strip()) for item in raw.split(",") if item.strip()]
    if not values or any(v < 0.0 for v in values):
        raise ValueError(f"Expected non-negative floats, got: {raw!r}")
    return values


def _alpha_tag(idx: int) -> str:
    letters = "abcdefghijklmnopqrstuvwxyz"
    a = letters[(idx // (26 * 26)) % 26]
    b = letters[(idx // 26) % 26]
    c = letters[idx % 26]
    return f"{a}{b}{c}"


def generate_unique_prompts(count: int, seed: int) -> list[str]:
    """Generate count deterministic unique prompts with distinct numeric tags."""
    rng = random.Random(seed)
    prompts: list[str] = []
    for idx in range(count):
        nonce = rng.randint(1000, 9999)
        prompts.append(
            f"Explain banking case {idx + 1} ref {nonce}: summarize rules concisely."
        )
    return prompts


def generate_faq_prompts(count: int, seed: int) -> list[str]:
    """Generate count unique short FAQ-style prompts for auto_router testing."""
    rng = random.Random(seed)
    indices = list(range(count))
    rng.shuffle(indices)
    return [
        f"{_FAQ_TEMPLATES[idx % len(_FAQ_TEMPLATES)]} ({_alpha_tag(idx)})?"
        for idx in indices
    ]


def build_exact_hit_payload(model: str = "openai/gpt-oss-120b") -> dict[str, Any]:
    """Build the canonical repeated chat payload used by exact_hit."""
    return {
        "model": model,
        "messages": [{"role": "user", "content": "What are the wire transfer fees?"}],
        "temperature": 0.0,
        "max_tokens": 128,
    }


def build_load_payloads(
    scenario: str, count: int, seed: int
) -> list[dict[str, Any]]:
    """Build request JSON bodies for one scenario."""
    if scenario == "exact_hit":
        base = build_exact_hit_payload()
        return [dict(base) for _ in range(count)]
    if scenario == "hosted_miss":
        prompts = generate_unique_prompts(count, seed=seed)
        return [
            {
                "model": "openai/gpt-oss-120b",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 128,
            }
            for prompt in prompts
        ]
    if scenario == "auto_router":
        prompts = generate_faq_prompts(count, seed=seed)
        return [
            {
                "model": "auto",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 128,
            }
            for prompt in prompts
        ]
    raise ValueError(f"Unknown scenario: {scenario}")


def compute_latency_stats(latencies_ms: list[float]) -> dict[str, float]:
    """Compute mean, p50, p95, and p99 latency in milliseconds."""
    if not latencies_ms:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    return {
        "mean_ms": round(sum(latencies_ms) / len(latencies_ms), 3),
        "p50_ms": round(percentile(latencies_ms, 50.0), 3),
        "p95_ms": round(percentile(latencies_ms, 95.0), 3),
        "p99_ms": round(percentile(latencies_ms, 99.0), 3),
    }


def compute_overhead(
    gateway_stats: dict[str, float], baseline_stats: dict[str, float]
) -> dict[str, float]:
    """Compute gateway minus direct-stub overhead at p50 and p95 percentiles."""
    return {
        "overhead_p50_ms": round(
            float(gateway_stats["p50_ms"]) - float(baseline_stats["p50_ms"]), 3
        ),
        "overhead_p95_ms": round(
            float(gateway_stats["p95_ms"]) - float(baseline_stats["p95_ms"]), 3
        ),
    }


def build_temp_config(
    base_settings_path: Path,
    tmp_dir: Path,
    hosted_url: str,
    local_url: str,
    scenario: str,
) -> dict[str, Any]:
    """Create a temporary gateway settings dict without touching configs/settings.yaml."""
    with base_settings_path.open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)

    root = base_settings_path.parent.parent
    cfg["gateway"]["groq_base_url"] = f"{hosted_url.rstrip('/')}/openai/v1"
    cfg["gateway"]["ollama_base_url"] = local_url.rstrip("/")
    cfg["gateway"]["db_path"] = str(tmp_dir / "gateway.db")
    cfg["gateway"]["pricing_path"] = str(root / "configs" / "pricing.yaml")

    # auto_router disables caching so every prompt exercises the embedding router.
    cache_on = scenario != "auto_router"
    cfg["cache"]["enabled"] = cache_on
    cfg["cache"]["exact_enabled"] = cache_on
    cfg["cache"]["semantic_enabled"] = cache_on
    cfg["cache"]["exact_db_path"] = str(tmp_dir / "cache_exact.db")
    cfg["cache"]["semantic_db_path"] = str(tmp_dir / "cache_semantic.db")

    cfg["router"]["active"] = "embedding"
    cfg["router"]["model_path"] = str(root / "data" / "router_model.joblib")

    cfg["keys"] = {
        "default": {
            "rpm": 1_000_000,
            "daily_budget_usd": 1000.0,
            "on_budget_exceeded": "reject",
        },
        "overrides": {
            "dev-key-change-me": {
                "rpm": 1_000_000,
                "daily_budget_usd": 1000.0,
                "on_budget_exceeded": "local",
            }
        },
    }
    return cfg


def _wait_for_health(url: str, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(f"{url}/health", timeout=1.0)
            if resp.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"Service at {url} did not become healthy within {timeout_s}s")


class _ProcessMonitor:
    """Sample peak RSS memory and mean CPU% for a subprocess when psutil exists."""

    def __init__(self, pid: int) -> None:
        self._pid = pid
        self._stop = threading.Event()
        self._rss_samples: list[float] = []
        self._cpu_samples: list[float] = []
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start background sampling if psutil is installed."""
        if psutil is None:
            return
        proc = psutil.Process(self._pid)
        proc.cpu_percent(interval=None)

        def _poll() -> None:
            while not self._stop.is_set():
                try:
                    self._rss_samples.append(proc.memory_info().rss / (1024.0 * 1024.0))
                    self._cpu_samples.append(proc.cpu_percent(interval=None))
                except psutil.Error:
                    break
                self._stop.wait(0.1)

        self._thread = threading.Thread(target=_poll, daemon=True)
        self._thread.start()

    def stop(self) -> tuple[float | None, float | None]:
        """Stop sampling and return (peak_rss_mb, mean_cpu_pct)."""
        if psutil is None or self._thread is None:
            return None, None
        self._stop.set()
        self._thread.join(timeout=1.0)
        peak_rss = round(max(self._rss_samples), 2) if self._rss_samples else None
        mean_cpu = (
            round(sum(self._cpu_samples) / len(self._cpu_samples), 2)
            if self._cpu_samples
            else None
        )
        return peak_rss, mean_cpu


async def _drive_requests(
    base_url: str,
    path: str,
    headers: dict[str, str],
    payloads: list[dict[str, Any]],
    concurrency: int,
) -> dict[str, Any]:
    latencies_ms: list[float] = []
    errors = 0
    local_routed = 0
    limits = httpx.Limits(
        max_connections=max(concurrency * 2, 100),
        max_keepalive_connections=max(concurrency * 2, 100),
    )

    idx_iter = iter(payloads)
    lock = asyncio.Lock()

    async with httpx.AsyncClient(
        base_url=base_url, timeout=120.0, limits=limits
    ) as client:

        async def _worker() -> None:
            nonlocal errors, local_routed
            while True:
                async with lock:
                    payload = next(idx_iter, None)
                if payload is None:
                    return
                req_start = time.perf_counter()
                try:
                    resp = await client.post(path, json=payload, headers=headers)
                    elapsed_ms = (time.perf_counter() - req_start) * 1000.0
                    latencies_ms.append(elapsed_ms)
                    if resp.status_code >= 400:
                        errors += 1
                    else:
                        route = resp.headers.get("X-Route") or ""
                        if route == "local":
                            local_routed += 1
                except httpx.HTTPError:
                    elapsed_ms = (time.perf_counter() - req_start) * 1000.0
                    latencies_ms.append(elapsed_ms)
                    errors += 1

        wall_start = time.perf_counter()
        await asyncio.gather(*[_worker() for _ in range(concurrency)])
        wall_elapsed = max(1e-9, time.perf_counter() - wall_start)

    return {
        "latencies_ms": latencies_ms,
        "elapsed_s": wall_elapsed,
        "throughput_rps": round(len(payloads) / wall_elapsed, 2),
        "error_count": errors,
        "error_rate": round(errors / len(payloads), 6) if payloads else 0.0,
        "local_share": round(local_routed / len(payloads), 6) if payloads else 0.0,
    }


def _run_phase(
    base_url: str,
    path: str,
    headers: dict[str, str],
    warmup_payloads: list[dict[str, Any]],
    measured_payloads: list[dict[str, Any]],
    concurrency: int,
    prime_payload: dict[str, Any] | None = None,
    gateway_pid: int | None = None,
) -> dict[str, Any]:
    async def _runner() -> dict[str, Any]:
        if prime_payload is not None:
            async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
                prime_resp = await client.post(path, json=prime_payload, headers=headers)
                if prime_resp.status_code >= 400:
                    raise RuntimeError(
                        f"Priming request failed with HTTP {prime_resp.status_code}"
                    )
        if warmup_payloads:
            await _drive_requests(base_url, path, headers, warmup_payloads, concurrency)

        monitor = _ProcessMonitor(gateway_pid) if gateway_pid is not None else None
        if monitor is not None:
            monitor.start()
        measured = await _drive_requests(
            base_url, path, headers, measured_payloads, concurrency
        )
        peak_rss, mean_cpu = monitor.stop() if monitor is not None else (None, None)
        measured["peak_rss_mb"] = peak_rss
        measured["mean_cpu_pct"] = mean_cpu
        return measured

    return asyncio.run(_runner())


def _start_stub(port: int, delay_ms: float) -> subprocess.Popen:
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "eval.load.stub_upstream",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--delay-ms",
            str(delay_ms),
        ],
        cwd=str(_ROOT),
    )
    _wait_for_health(f"http://127.0.0.1:{port}")
    return proc


def _start_gateway(
    port: int, cfg_path: Path, env_path: Path
) -> subprocess.Popen:
    env = {
        **os.environ,
        "LOAD_TEST_CONFIG": str(cfg_path),
        "LOAD_TEST_ENV": str(env_path),
    }
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "eval.load.gateway_app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--workers",
            "1",
            "--log-level",
            "warning",
            "--no-access-log",
        ],
        cwd=str(_ROOT),
        env=env,
    )
    _wait_for_health(f"http://127.0.0.1:{port}")
    return proc


def _stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def run_load_study(
    concurrency_levels: list[int],
    requests: int,
    warmup: int,
    stub_delays_ms: list[float],
    scenarios: tuple[str, ...],
    seed: int,
    out_name: str,
    gateway_port: int = 8010,
    hosted_stub_port: int = 9001,
    local_stub_port: int = 9002,
    spawn_stubs: bool = True,
) -> dict[str, Any]:
    """Run direct baseline and gateway load scenarios and save CSV, JSON, and PNG."""
    if psutil is None:
        print("psutil is not installed; skipping gateway peak RSS and mean CPU% sampling.")

    tmp_root = _ROOT / "results" / "tmp" / f"load_{uuid.uuid4().hex[:8]}"
    tmp_root.mkdir(parents=True, exist_ok=True)
    env_path = tmp_root / "load.env"
    env_path.write_text(
        "GATEWAY_API_KEYS=dev-key-change-me\nGROQ_API_KEY=stub-key\n",
        encoding="utf-8",
    )
    base_cfg_path = _ROOT / "configs" / "settings.yaml"
    hosted_url = f"http://127.0.0.1:{hosted_stub_port}"
    local_url = f"http://127.0.0.1:{local_stub_port}"
    gateway_url = f"http://127.0.0.1:{gateway_port}"
    headers = {
        "Authorization": "Bearer dev-key-change-me",
        "Content-Type": "application/json",
    }

    baselines: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    sample_configs: dict[str, Any] = {}

    try:
        for delay_ms in stub_delays_ms:
            hosted_proc = _start_stub(hosted_stub_port, delay_ms) if spawn_stubs else None
            local_proc = _start_stub(local_stub_port, delay_ms) if spawn_stubs else None
            try:
                baseline_by_conc: dict[int, dict[str, float]] = {}
                for conc in concurrency_levels:
                    warm_base = build_load_payloads("hosted_miss", warmup, seed + conc)
                    meas_base = build_load_payloads(
                        "hosted_miss", requests, seed + 1000 + conc
                    )
                    base_res = _run_phase(
                        base_url=hosted_url,
                        path="/openai/v1/chat/completions",
                        headers={"Content-Type": "application/json"},
                        warmup_payloads=warm_base,
                        measured_payloads=meas_base,
                        concurrency=conc,
                    )
                    base_stats = compute_latency_stats(base_res["latencies_ms"])
                    base_stats["throughput_rps"] = base_res["throughput_rps"]
                    baseline_by_conc[conc] = base_stats
                    baselines.append(
                        {
                            "concurrency": conc,
                            "stub_delay_ms": delay_ms,
                            "requests": requests,
                            "throughput_rps": base_res["throughput_rps"],
                            **{k: v for k, v in base_stats.items() if k != "throughput_rps"},
                            "error_count": base_res["error_count"],
                            "error_rate": base_res["error_rate"],
                        }
                    )

                for scenario in scenarios:
                    for conc in concurrency_levels:
                        run_dir = tmp_root / f"{scenario}_{int(delay_ms)}_{conc}"
                        run_dir.mkdir(parents=True, exist_ok=True)
                        cfg_dict = build_temp_config(
                            base_cfg_path, run_dir, hosted_url, local_url, scenario
                        )
                        sample_configs.setdefault(scenario, cfg_dict)
                        cfg_path = run_dir / "settings.yaml"
                        cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

                        warm_payloads = build_load_payloads(
                            scenario, warmup, seed + 2000 + conc
                        )
                        meas_payloads = build_load_payloads(
                            scenario, requests, seed + 3000 + conc
                        )
                        prime = (
                            build_exact_hit_payload()
                            if scenario == "exact_hit"
                            else None
                        )

                        gw_proc = _start_gateway(gateway_port, cfg_path, env_path)
                        try:
                            gw_res = _run_phase(
                                base_url=gateway_url,
                                path="/v1/chat/completions",
                                headers=headers,
                                warmup_payloads=warm_payloads,
                                measured_payloads=meas_payloads,
                                concurrency=conc,
                                prime_payload=prime,
                                gateway_pid=gw_proc.pid,
                            )
                        finally:
                            _stop_proc(gw_proc)
                            shutil.rmtree(run_dir, ignore_errors=True)

                        gw_stats = compute_latency_stats(gw_res["latencies_ms"])
                        base_stats = baseline_by_conc[conc]
                        overhead = compute_overhead(gw_stats, base_stats)
                        rows.append(
                            {
                                "scenario": scenario,
                                "concurrency": conc,
                                "stub_delay_ms": delay_ms,
                                "requests": requests,
                                "throughput_rps": gw_res["throughput_rps"],
                                "p50_ms": gw_stats["p50_ms"],
                                "p95_ms": gw_stats["p95_ms"],
                                "p99_ms": gw_stats["p99_ms"],
                                "mean_ms": gw_stats["mean_ms"],
                                "baseline_p50_ms": base_stats["p50_ms"],
                                "baseline_p95_ms": base_stats["p95_ms"],
                                "baseline_throughput_rps": base_stats["throughput_rps"],
                                "overhead_p50_ms": overhead["overhead_p50_ms"],
                                "overhead_p95_ms": overhead["overhead_p95_ms"],
                                "error_count": gw_res["error_count"],
                                "error_rate": gw_res["error_rate"],
                                "local_share": (
                                    gw_res["local_share"]
                                    if scenario == "auto_router"
                                    else 0.0
                                ),
                                "peak_rss_mb": gw_res["peak_rss_mb"],
                                "mean_cpu_pct": gw_res["mean_cpu_pct"],
                            }
                        )
            finally:
                _stop_proc(hosted_proc)
                _stop_proc(local_proc)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    report = {
        "out_name": out_name,
        "seed": seed,
        "requests": requests,
        "warmup": warmup,
        "concurrency_levels": concurrency_levels,
        "stub_delay_ms_levels": stub_delays_ms,
        "scenarios": list(scenarios),
        "note": RELATIVE_NOTE,
        "auto_router_note": AUTO_ROUTER_NOTE,
        "environment": {
            "python_version": platform.python_version(),
            "os": platform.platform(),
            "cpu_count": os.cpu_count(),
            "uvicorn_workers": 1,
            "psutil_available": psutil is not None,
        },
        "config": sample_configs,
        "baselines": baselines,
        "rows": rows,
    }
    save_outputs(report, _ROOT / "results" / "load", out_name)
    return report


def save_outputs(
    report: dict[str, Any], results_dir: Path, out_name: str
) -> tuple[Path, Path, Path]:
    """Write load test JSON, CSV, and throughput/p95 plot."""
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"{out_name}.json"
    csv_path = results_dir / f"{out_name}.csv"
    png_path = results_dir / f"{out_name}.png"

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(report["rows"])

    _save_plot(report["rows"], report["scenarios"], png_path)
    return json_path, csv_path, png_path


def _save_plot(
    rows: list[dict[str, Any]], scenarios: list[str], png_path: Path
) -> None:
    if not rows or not scenarios:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.set_title("No load-test rows")
        fig.savefig(png_path, dpi=150)
        plt.close(fig)
        return

    df = pd.DataFrame(rows)
    n_scen = len(scenarios)
    fig, axes = plt.subplots(2, n_scen, figsize=(4.5 * n_scen, 7), sharex=True)
    if n_scen == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    delays = sorted(df["stub_delay_ms"].unique())
    for col, scenario in enumerate(scenarios):
        sub_s = df[df["scenario"] == scenario]
        for delay in delays:
            sub = sub_s[sub_s["stub_delay_ms"] == delay].sort_values("concurrency")
            axes[0, col].plot(
                sub["concurrency"], sub["throughput_rps"], marker="o", label=f"{delay:g}ms"
            )
            axes[1, col].plot(
                sub["concurrency"], sub["p95_ms"], marker="o", label=f"{delay:g}ms"
            )
        axes[0, col].set_title(scenario)
        axes[0, col].set_ylabel("Throughput (req/s)")
        axes[1, col].set_ylabel("p95 Latency (ms)")
        axes[1, col].set_xlabel("Concurrency")
        for r in (0, 1):
            axes[r, col].grid(True, linestyle=":", alpha=0.6)
            axes[r, col].legend(title="Stub delay")

    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def print_report(report: dict[str, Any]) -> None:
    """Print the relative-overhead note and load-test summary table."""
    print(report["note"])
    print(report["auto_router_note"])
    df = pd.DataFrame(report["rows"]).astype(object).fillna("-")
    print()
    print(df.to_string(index=False))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the gateway overhead load test."""
    parser = argparse.ArgumentParser(
        description="Measure LLM gateway overhead against a local HTTP stub."
    )
    parser.add_argument("--concurrency", type=str, default="1,10,50,100")
    parser.add_argument("--requests", type=int, default=2000)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--stub-delay-ms", type=str, default="0,50")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--scenarios", type=str, default="hosted_miss,exact_hit,auto_router"
    )
    parser.add_argument("--gateway-port", type=int, default=8010)
    parser.add_argument("--hosted-stub-port", type=int, default=9001)
    parser.add_argument("--local-stub-port", type=int, default=9002)
    parser.add_argument("--no-spawn-stubs", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    """Parse CLI flags, run load scenarios, save outputs, and print summary."""
    args = parse_args()
    scenarios = tuple(s.strip() for s in args.scenarios.split(",") if s.strip())
    report = run_load_study(
        concurrency_levels=parse_int_list(args.concurrency),
        requests=args.requests,
        warmup=args.warmup,
        stub_delays_ms=parse_float_list(args.stub_delay_ms),
        scenarios=scenarios,
        seed=args.seed,
        out_name=args.out,
        gateway_port=args.gateway_port,
        hosted_stub_port=args.hosted_stub_port,
        local_stub_port=args.local_stub_port,
        spawn_stubs=not args.no_spawn_stubs,
    )
    print_report(report)


if __name__ == "__main__":
    main()
