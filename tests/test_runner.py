import json
from pathlib import Path

import httpx

from eval.runner import load_jsonl, run_experiment


def _runner_cfg() -> dict:
    return {
        "gateway_url": "http://127.0.0.1:8000",
        "results_dir": "results/runs",
        "progress_every": 10,
        "retry_limit": 3,
        "default_retry_wait_s": 60,
        "max_tokens_by_kind": {"faq": 300, "medium": 600, "hard": 1500},
        "model_limits": {
            "openai/gpt-oss-120b": {"rpm": 25, "tpm": 6500},
        },
    }


def _write_workload(path: Path, count: int) -> None:
    kinds = ["faq", "medium", "hard"]
    with path.open("w", encoding="utf-8") as fh:
        for idx in range(count):
            row = {
                "request_id": f"req-{idx:03d}",
                "kind": kinds[idx % len(kinds)],
                "prompt": f"Prompt {idx}",
            }
            fh.write(json.dumps(row) + "\n")


def _ok_payload(content: str, finish_reason: str = "stop", tokens: int = 10) -> dict:
    return {
        "id": "chatcmpl-1",
        "model": "openai/gpt-oss-120b",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": tokens,
            "completion_tokens": tokens,
            "total_tokens": tokens * 2,
        },
        "cost_usd": 0.0001,
        "route": "hosted",
        "cache_status": "miss",
        "request_id": "gw-1",
    }


def test_runner_status_labels(tmp_path: Path) -> None:
    """Verify runner records ok, empty, truncated, and error statuses accurately."""
    workload = tmp_path / "w.jsonl"
    _write_workload(workload, 4)
    call_idx = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        idx = call_idx["n"]
        call_idx["n"] += 1
        if idx == 0:
            return httpx.Response(200, json=_ok_payload("Good answer", "stop"))
        if idx == 1:
            return httpx.Response(200, json=_ok_payload("   ", "stop"))
        if idx == 2:
            return httpx.Response(200, json=_ok_payload("Cut off", "length"))
        return httpx.Response(502, json={"detail": "bad gateway"})

    summary = run_experiment(
        workload_path=workload,
        model="openai/gpt-oss-120b",
        out_name="status_test",
        cfg=_runner_cfg(),
        api_key="test-key",
        results_dir=tmp_path / "runs",
        transport=httpx.MockTransport(handler),
    )

    rows = load_jsonl(tmp_path / "runs" / "status_test.jsonl")
    assert [row["status"] for row in rows] == ["ok", "empty", "truncated", "error"]
    assert summary["counts_by_status"] == {
        "ok": 1,
        "empty": 1,
        "truncated": 1,
        "error": 1,
    }


def test_runner_retries_on_429_with_retry_after(tmp_path: Path) -> None:
    """Verify HTTP 429 waits for Retry-After seconds and succeeds on retry."""
    workload = tmp_path / "w.jsonl"
    _write_workload(workload, 1)
    attempts = {"n": 0}
    waits: list[float] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(
                429, headers={"Retry-After": "3"}, json={"detail": "slow down"}
            )
        return httpx.Response(200, json=_ok_payload("Recovered", "stop"))

    summary = run_experiment(
        workload_path=workload,
        model="openai/gpt-oss-120b",
        out_name="retry_test",
        cfg=_runner_cfg(),
        api_key="test-key",
        results_dir=tmp_path / "runs",
        transport=httpx.MockTransport(handler),
        sleeper=waits.append,
    )

    assert attempts["n"] == 2
    assert waits == [3.0]
    assert summary["counts_by_status"] == {"ok": 1}


def test_runner_resumes_skipping_ok_requests(tmp_path: Path) -> None:
    """Verify runner skips request_ids with status ok and re-runs failed ones."""
    workload = tmp_path / "w.jsonl"
    _write_workload(workload, 3)
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    prior_jsonl = runs_dir / "resume_test.jsonl"
    prior_jsonl.write_text(
        "\n".join(
            [
                json.dumps({"request_id": "req-000", "kind": "faq", "status": "ok", "prompt_tokens": 5, "completion_tokens": 5, "cost_usd": 0.0, "latency_ms": 10.0}),
                json.dumps({"request_id": "req-001", "kind": "medium", "status": "error", "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "latency_ms": 10.0}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    sent_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sent_prompts.append(body["messages"][0]["content"])
        return httpx.Response(200, json=_ok_payload("done", "stop"))

    summary = run_experiment(
        workload_path=workload,
        model="openai/gpt-oss-120b",
        out_name="resume_test",
        cfg=_runner_cfg(),
        api_key="test-key",
        results_dir=runs_dir,
        transport=httpx.MockTransport(handler),
    )

    assert sent_prompts == ["Prompt 1", "Prompt 2"]
    assert summary["counts_by_status"] == {"ok": 3}


def test_runner_stops_on_token_budget_and_can_resume(
    tmp_path: Path, capsys
) -> None:
    """Verify --max-tokens-per-run stops cleanly and prints resume guidance."""
    workload = tmp_path / "w.jsonl"
    _write_workload(workload, 4)
    runs_dir = tmp_path / "runs"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_ok_payload("ok", "stop", tokens=50))

    first = run_experiment(
        workload_path=workload,
        model="openai/gpt-oss-120b",
        out_name="budget_test",
        cfg=_runner_cfg(),
        api_key="test-key",
        results_dir=runs_dir,
        max_tokens_per_run=150,
        transport=httpx.MockTransport(handler),
    )

    captured = capsys.readouterr().out
    assert "resume" in captured.lower()
    assert first["total_requests"] == 2

    second = run_experiment(
        workload_path=workload,
        model="openai/gpt-oss-120b",
        out_name="budget_test",
        cfg=_runner_cfg(),
        api_key="test-key",
        results_dir=runs_dir,
        transport=httpx.MockTransport(handler),
    )
    assert second["total_requests"] == 4


def test_runner_cache_bypass_header_and_cache_status_recorded(tmp_path: Path) -> None:
    """Verify --cache-bypass sends X-Cache-Bypass: true and records cache_status."""
    workload = tmp_path / "w.jsonl"
    _write_workload(workload, 1)
    seen_headers: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(request.headers.get("X-Cache-Bypass"))
        payload = _ok_payload("ok", "stop")
        payload["cache_status"] = "bypass"
        payload["routed_to"] = "openai/gpt-oss-120b"
        payload["route_reason"] = "explicit"
        return httpx.Response(200, json=payload)

    run_experiment(
        workload_path=workload,
        model="openai/gpt-oss-120b",
        out_name="bypass_test",
        cfg=_runner_cfg(),
        api_key="test-key",
        results_dir=tmp_path / "runs",
        cache_bypass=True,
        transport=httpx.MockTransport(handler),
    )

    rows = load_jsonl(tmp_path / "runs" / "bypass_test.jsonl")
    assert seen_headers == ["true"]
    assert rows[0]["cache_status"] == "bypass"
    assert rows[0]["route"] == "hosted"
    assert rows[0]["routed_to"] == "openai/gpt-oss-120b"
    assert rows[0]["route_reason"] == "explicit"
