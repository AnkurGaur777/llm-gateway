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

## Datasets and licences

- `PolyAI/banking77`: CC-BY-4.0 (Creative Commons Attribution 4.0 International)
- `openai/gsm8k` (`main` config): MIT
- `databricks/databricks-dolly-15k`: CC-BY-SA-3.0 (Creative Commons Attribution-ShareAlike 3.0 Unported)

The traffic mixes (`default`, `hard_heavy`, `repeat_heavy`) and repeat/Zipf parameters in `configs/workload.yaml` are synthetic assumptions used to benchmark routing and semantic-cache behaviour rather than measured production traffic.
