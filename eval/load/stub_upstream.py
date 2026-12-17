import argparse
import asyncio
from typing import Any

import uvicorn
from fastapi import FastAPI


def create_stub_app(delay_ms: float = 0.0) -> FastAPI:
    """Create a lightweight FastAPI stub mimicking hosted and local chat endpoints."""
    app = FastAPI(title="load-test-stub")
    delay_s = max(0.0, float(delay_ms)) / 1000.0

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Return stub health status."""
        return {"status": "ok"}

    @app.post("/openai/v1/chat/completions")
    async def hosted_chat(_payload: dict[str, Any]) -> dict[str, Any]:
        """Return fixed OpenAI-compatible completion after configured delay."""
        if delay_s > 0.0:
            await asyncio.sleep(delay_s)
        return {
            "id": "stub-cmpl-1",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Stub hosted response."},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        }

    @app.post("/api/chat")
    async def local_chat(_payload: dict[str, Any]) -> dict[str, Any]:
        """Return fixed Ollama-compatible completion after configured delay."""
        if delay_s > 0.0:
            await asyncio.sleep(delay_s)
        return {
            "message": {"role": "assistant", "content": "Stub local response."},
            "prompt_eval_count": 100,
            "eval_count": 50,
            "done_reason": "stop",
        }

    return app


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local HTTP stub upstream server.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9001)
    parser.add_argument("--delay-ms", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    """Start single-worker uvicorn server for the stub upstream."""
    args = _parse_args()
    stub = create_stub_app(delay_ms=args.delay_ms)
    uvicorn.run(
        stub,
        host=args.host,
        port=args.port,
        workers=1,
        log_level="warning",
        access_log=False,
    )


if __name__ == "__main__":
    main()
