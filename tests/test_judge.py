import csv
import json
from pathlib import Path

import httpx
import pytest

from eval.judge import (
    bootstrap_retention_ci,
    combine_verdicts,
    map_order_winner,
    prepare_judge_sample,
    run_judge,
)
from eval.judge_client import GeminiJudgeClient, JudgeClientError, JudgeResponse


def test_gemini_judge_client_request_and_retries() -> None:
    """Verify Gemini client sends x-goog-api-key, JSON mode, and retries 429/5xx."""
    attempts = {"n": 0}
    waits: list[float] = []
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        captured["key"] = request.headers.get("x-goog-api-key")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        if attempts["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "4"})
        if attempts["n"] == 2:
            return httpx.Response(503)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": '{"winner": "1", "reason": "More accurate."}'}
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 50,
                    "candidatesTokenCount": 12,
                    "totalTokenCount": 62,
                },
            },
        )

    client = GeminiJudgeClient(
        api_key="test-gemini-key",
        model="gemini-3.5-flash-lite",
        temperature=0.0,
        max_output_tokens=400,
        rpm=12,
        transport=httpx.MockTransport(handler),
        sleeper=waits.append,
    )
    resp = client.generate_json("Compare answers")

    assert captured["key"] == "test-gemini-key"
    assert captured["body"]["generationConfig"]["responseMimeType"] == "application/json"
    assert captured["body"]["generationConfig"]["temperature"] == 0.0
    assert attempts["n"] == 3
    assert waits == [4.0, 4.0]
    assert resp.total_tokens == 62

    with pytest.raises(JudgeClientError, match="GEMINI_API_KEY"):
        GeminiJudgeClient(api_key="   ")


def test_order_mapping_and_combine_rule() -> None:
    """Verify blind order mapping and tie fallback on disagreement."""
    assert map_order_winner("1", "cand_first") == "candidate"
    assert map_order_winner("2", "cand_first") == "reference"
    assert map_order_winner("1", "ref_first") == "reference"
    assert map_order_winner("2", "ref_first") == "candidate"
    assert map_order_winner("tie", "ref_first") == "tie"

    assert combine_verdicts("candidate", "candidate") == "candidate_win"
    assert combine_verdicts("reference", "reference") == "reference_win"
    assert combine_verdicts("candidate", "reference") == "tie"
    assert combine_verdicts("tie", "candidate") == "tie"


class _FakeJudgeClient:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    def generate_json(self, prompt: str) -> JudgeResponse:
        self.prompts.append(prompt)
        text = self.responses.pop(0)
        return JudgeResponse(text=text, prompt_tokens=30, completion_tokens=10, total_tokens=40)


def _sample_pairs() -> list[dict]:
    return [
        {
            "request_id": "r1",
            "kind": "faq",
            "prompt": "Where is my card?",
            "candidate_answer": "Check the app.",
            "reference_answer": "Track it in the app.",
        },
        {
            "request_id": "r2",
            "kind": "medium",
            "prompt": "Summarize AI.",
            "candidate_answer": "AI learns patterns.",
            "reference_answer": "Artificial intelligence models learn from data.",
        },
    ]


def test_run_judge_yes_guard_budget_guard_and_resume(tmp_path: Path) -> None:
    """Verify --yes guard, daily_call_budget guard, resume, and blind human sample."""
    pairs = _sample_pairs()
    fake = _FakeJudgeClient([])

    preview = run_judge(
        sample_pairs=pairs,
        out_name="j1",
        results_dir=tmp_path,
        daily_call_budget=450,
        yes=False,
        client=fake,
    )
    assert preview is None
    assert fake.prompts == []

    with pytest.raises(RuntimeError, match="daily_call_budget"):
        run_judge(
            sample_pairs=pairs,
            out_name="j1",
            results_dir=tmp_path,
            daily_call_budget=3,
            yes=True,
            client=fake,
        )

    # Pre-record (r1, cand_first) so resume makes 3 calls instead of 4.
    jsonl_path = tmp_path / "j1.jsonl"
    jsonl_path.write_text(
        json.dumps(
            {
                "request_id": "r1",
                "kind": "faq",
                "order": "cand_first",
                "raw_winner": "1",
                "mapped_verdict": "candidate",
                "reason": "Direct.",
                "prompt_tokens": 25,
                "completion_tokens": 8,
                "total_tokens": 33,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # r1 ref_first -> "2" (candidate) => candidate_win
    # r2 cand_first -> "1" (candidate), r2 ref_first -> "1" (reference) => tie
    fake_resume = _FakeJudgeClient(
        [
            '{"winner": "2", "reason": "Answer 2 is better."}',
            '{"winner": "1", "reason": "Answer 1 is concise."}',
            '{"winner": "1", "reason": "Answer 1 is thorough."}',
        ]
    )
    report = run_judge(
        sample_pairs=pairs,
        out_name="j1",
        results_dir=tmp_path,
        daily_call_budget=450,
        yes=True,
        client=fake_resume,
        seed=42,
        human_sample_size=2,
        bootstrap_resamples=1000,
    )

    assert report is not None
    assert report["calls_made_this_run"] == 3
    assert report["total_calls_recorded"] == 4
    assert report["overall"]["candidate_wins"] == 1
    assert report["overall"]["ties"] == 1
    assert report["overall"]["quality_retention"] == 1.0
    assert report["overall"]["position_consistency_rate"] == pytest.approx(0.5)

    with (tmp_path / "j1.human_sample.csv").open("r", encoding="utf-8", newline="") as fh:
        human_rows = list(csv.DictReader(fh))
    assert len(human_rows) == 2
    assert all(r["human_verdict"] == "" for r in human_rows)
    human_key = json.loads((tmp_path / "j1.human_key.json").read_text(encoding="utf-8"))
    assert set(human_key["r1"].values()) >= {"candidate", "reference"}


def test_bootstrap_retention_ci_is_deterministic() -> None:
    """Verify paired bootstrap 95% CI is deterministic for a fixed seed."""
    flags = [1.0, 1.0, 0.0, 1.0]
    ci_a = bootstrap_retention_ci(flags, n_resamples=1000, seed=42)
    ci_b = bootstrap_retention_ci(flags, n_resamples=1000, seed=42)
    assert ci_a == ci_b
    assert ci_a[0] <= 0.75 <= ci_a[1]


def test_prepare_judge_sample_uses_all_when_within_sample_size_and_skip_human(
    tmp_path: Path,
) -> None:
    """Verify use-all-pairs rule preserves order and --skip-human-sample omits files."""
    workload = [
        {"request_id": "r2", "kind": "medium", "prompt": "p2"},
        {"request_id": "r1", "kind": "faq", "prompt": "p1"},
    ]
    cand = [
        {"request_id": "r1", "status": "ok", "content": "c1"},
        {"request_id": "r2", "status": "ok", "content": "c2"},
    ]
    ref = [
        {"request_id": "r1", "status": "ok", "content": "ref1"},
        {"request_id": "r2", "status": "ok", "content": "ref2"},
    ]
    pairs = prepare_judge_sample(
        workload, cand, ref, kinds=["faq", "medium"], sample_size=10, seed=42
    )
    assert [p["request_id"] for p in pairs] == ["r2", "r1"]

    fake = _FakeJudgeClient(
        [
            '{"winner": "1", "reason": "ok"}',
            '{"winner": "2", "reason": "ok"}',
            '{"winner": "tie", "reason": "same"}',
            '{"winner": "tie", "reason": "same"}',
        ]
    )
    run_judge(
        sample_pairs=pairs,
        out_name="skip_human",
        results_dir=tmp_path,
        daily_call_budget=450,
        yes=True,
        client=fake,
        skip_human_sample=True,
    )
    assert not (tmp_path / "skip_human.human_sample.csv").exists()
    assert not (tmp_path / "skip_human.human_key.json").exists()
