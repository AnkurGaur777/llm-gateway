# llm-gateway

Semantic-cache similarity-threshold evaluation on Banking77.

## Structure

- `src/gateway/`: FastAPI gateway, auth, pricing, SQLite store, and Ollama provider
- `eval/`: dataset preparation and evaluation scripts
- `configs/`: YAML configuration (`settings.yaml`, `pricing.yaml`)
- `data/`: generated datasets (gitignored)
- `results/`: threshold sweep outputs (`threshold_sweep.csv` gitignored, `threshold_curve.png` tracked)
- `tests/`: unit tests

## Setup (Windows PowerShell, Python 3.11)

```powershell
py -3.11 -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

```powershell
python eval/build_pairs.py
```

```powershell
python -m pytest
```

```powershell
python eval/sweep_threshold.py
```

```powershell
uvicorn gateway.app:app --app-dir src --host 127.0.0.1 --port 8000
```

```powershell
python eval/workload.py all
```

Note: baseline evaluation runs must be executed with `cache.enabled: false` in `configs/settings.yaml` or by passing `--cache-bypass` to `eval/runner.py`.

## Reliability and Fallbacks

`configs/settings.yaml` (`reliability`) configures retries with full-jitter exponential backoff, per-model circuit breakers, and fallback routing (`openai/gpt-oss-120b` -> `llama3.2:3b`). Requests for an explicitly named model (not only `model: "auto"`) also fall back when a fallback is configured. Fallback responses report `route: "fallback"`, `fallback_from`, and `attempts`, and are never written to the cache. The `attempts` field counts actual upstream provider calls (a circuit-breaker fail-fast rejection counts as 0 attempts).

## Fault-Injection Experiment

`eval/fault_injection.py` runs offline against fake providers on a deterministic virtual clock (no real sleeping or network calls). Reported latencies and outcomes describe the behaviour of the gateway reliability logic under simulated conditions, not real provider performance.

For `outage_and_recovery`, `requests_to_open` (1st request in the outage is `1`) and `requests_to_recover` (1st request after the provider heals is `1`) use 1-based indexing; `requests_to_recover` and `seconds_to_recover` are `None` when the breaker never opened (such as `baseline` mode). `wasted_probes` counts failed half-open probes during the outage.

Breaker thresholds must be tuned against fallback latency, because failures are recorded per request (after retries finish) and a slow fallback spreads failures out in time. With a 7 s local fallback and `failure_threshold: 5`, a 30 s window fits only ~4 requests sequentially, delaying opening until jitter compresses 5 consecutive requests inside 30 s (`results/fault/sensitivity.csv`):

| window_s | requests_to_open | hosted_provider_calls | fail_fast_rejections | wasted_probes | seconds_to_recover | p95_latency_ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30.0 | 59 | 312 | 6 | 2 | 1.7099 | 8418.98 |
| 120.0 | 5 | 166 | 44 | 20 | 15.042 | 7531.46 |

Known limitation: a slow provider multiplies latency through retries because there is no per-request deadline (in `slow_provider`, 3 attempts of a 60 s timeout plus retry backoff reach ~188 s before falling back, and each failure arrives > 30 s apart so the breaker never opens under `window_s: 30.0`).

## Budgets and rate limits

`configs/settings.yaml` (`keys`) defines per-API-key rate limits and daily UTC spend budgets (`default` applies to any key, while `overrides` maps either a hashed `api_key_id` or a raw key hashed at load time so raw keys are never stored or logged):

```yaml
keys:
  default:
    rpm: 60
    daily_budget_usd: 0.50
    on_budget_exceeded: reject
  overrides:
    dev-key-change-me:
      rpm: 120
      daily_budget_usd: 5.0
      on_budget_exceeded: local
```

- **Rate limiting**: Each key gets an in-memory token bucket (`capacity = rpm`, refilling at `rpm / 60` tokens/s) evaluated after authentication and before cache lookup, so cache hits still count and auth failures do not. Every response includes `X-RateLimit-Limit` and `X-RateLimit-Remaining`; an empty bucket returns `429` (`rate_limit_exceeded`) with `Retry-After` rounded up to whole seconds.
- **Daily budgets**: UTC-day spend is summed from `request_logs` (indexed on `(api_key_id, timestamp)`), cached in memory, and refreshed on startup and UTC midnight rollover. Only cost-incurring requests check `spent_today >= daily_budget_usd`; cache hits and local models are always served. Over-budget requests either return `429` (`budget_exceeded` with `Retry-After` until next UTC midnight) when `on_budget_exceeded: reject`, or downgrade to the local model (`route: "budget_downgrade"`, `X-Budget-Downgrade: true`, `cost_usd: 0`, uncached) when `on_budget_exceeded: local`.
- **Observability**: `GET /v1/usage` returns the calling key's current rate-limit tokens, UTC-day spend, remaining budget, request/cache/downgrade/rejection counts (with 429 rejections persisted in `key_rejections`), and `resets_at` (UTC ISO). `GET /stats` includes a `by_key` aggregate keyed by `api_key_id` hash.
- **Known limitation (concurrent overshoot)**: The budget check runs before calling the upstream provider without spend reservations, so concurrent in-flight requests for the same key can overshoot `daily_budget_usd` by at most `concurrency * cost_of_one_request`.

Worked example using the dev key (`dev-key-change-me`):

```powershell
curl.exe -sS -i -X POST http://127.0.0.1:8000/v1/chat/completions -H "Authorization: Bearer dev-key-change-me" -H "Content-Type: application/json" -d '{"model":"openai/gpt-oss-120b","messages":[{"role":"user","content":"What is 2+2?"}]}'
```

```text
HTTP/1.1 200 OK
x-ratelimit-limit: 120
x-ratelimit-remaining: 119
x-cost-usd: 0.000066
x-route: hosted
x-routed-to: openai/gpt-oss-120b
...
```

```powershell
curl.exe -sS http://127.0.0.1:8000/v1/usage -H "Authorization: Bearer dev-key-change-me"
```

```json
{"api_key_id":"57c8139db729","rpm_limit":120,"tokens_remaining":120.0,"spent_today_usd":0.000066,"daily_budget_usd":5.0,"remaining_usd":4.999934,"requests_today":1,"cache_hits_today":0,"downgrades_today":0,"rejected_today":0,"resets_at":"2026-12-17T00:00:00+00:00"}
```

## Full-gateway evaluation

Run the 500-request sample (`data/workloads/default.sample500.jsonl`) through `model: "auto"` with exact and semantic caching enabled:

1. Start the gateway with fresh SQLite state (`total_requests: 0` on `/stats`):

```powershell
Remove-Item data\gateway.db, data\cache_exact.db, data\cache_semantic.db -ErrorAction SilentlyContinue; uvicorn gateway.app:app --app-dir src --host 127.0.0.1 --port 8000
```

2. Execute the full-gateway workload run (resumable; refuses warm caches unless `--allow-warm-cache` is passed):

```powershell
python eval/runner.py --workload data/workloads/default.sample500.jsonl --model auto --api-key dev-key-change-me --out e2e_full
```

3. Run the statistical comparison and plotting script (`--seed 42 --resamples 10000`):

```powershell
python eval/full_eval.py --out full_eval --full-run results/runs/e2e_full.jsonl
```

| Config | Hard accuracy (95% CI) | Cost / 1k USD (95% CI) | Hosted share | Mean / p50 / p95 ms | Trunc / Err |
| --- | --- | --- | --- | --- | --- |
| `always_hosted` | TODO | TODO | TODO | TODO | TODO |
| `always_local` | TODO | TODO | TODO | TODO | TODO |
| `router_only` | TODO | TODO | TODO | TODO | TODO |
| `router_plus_cache` | TODO | TODO | TODO | TODO | TODO |

Limitations:
- Local model latency reflects slow local/CPU execution on this PC.
- Quality of FAQ/medium answers was not re-judged for this run; cache effects on those are reported via hit and false-hit rates only.

## Datasets and licences

- `PolyAI/banking77`: CC-BY-4.0 (Creative Commons Attribution 4.0 International)
- `openai/gsm8k` (`main` config): MIT
- `databricks/databricks-dolly-15k`: CC-BY-SA-3.0 (Creative Commons Attribution-ShareAlike 3.0 Unported)

The traffic mixes (`default`, `hard_heavy`, `repeat_heavy`) and repeat/Zipf parameters in `configs/workload.yaml` are synthetic assumptions used to benchmark routing and semantic-cache behaviour rather than measured production traffic.
