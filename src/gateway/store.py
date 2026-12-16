import contextlib
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class RequestLog:
    """Audit record for a single gateway request."""

    request_id: str
    api_key_id: str
    model: str
    route: str
    cache_status: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_ms: float
    status: int
    routed_to: str = ""
    route_reason: str = ""
    attempts: int = 1
    fallback_from: str | None = None
    timestamp: str | None = None


class RequestStore:
    """SQLite persistence for gateway request logs."""

    def __init__(self, db_path: Path) -> None:
        """Initialize the request store with a SQLite file path."""
        self.db_path = db_path

    def init_db(self) -> None:
        """Create request_logs if missing and migrate new columns safely."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS request_logs (
                    request_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    api_key_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    route TEXT NOT NULL,
                    routed_to TEXT NOT NULL DEFAULT '',
                    route_reason TEXT NOT NULL DEFAULT '',
                    attempts INTEGER NOT NULL DEFAULT 1,
                    fallback_from TEXT,
                    cache_status TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    status INTEGER NOT NULL
                )
                """
            )
            existing_cols = {
                row[1]
                for row in conn.execute("PRAGMA table_info(request_logs)").fetchall()
            }
            migrations = {
                "routed_to": "TEXT NOT NULL DEFAULT ''",
                "route_reason": "TEXT NOT NULL DEFAULT ''",
                "attempts": "INTEGER NOT NULL DEFAULT 1",
                "fallback_from": "TEXT",
            }
            for col, col_def in migrations.items():
                if col not in existing_cols:
                    conn.execute(
                        f"ALTER TABLE request_logs ADD COLUMN {col} {col_def}"
                    )

    def log_request(self, entry: RequestLog) -> None:
        """Insert a request record into SQLite."""
        timestamp = entry.timestamp or datetime.now(timezone.utc).isoformat()
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute(
                """
                INSERT INTO request_logs (
                    request_id,
                    timestamp,
                    api_key_id,
                    model,
                    route,
                    routed_to,
                    route_reason,
                    attempts,
                    fallback_from,
                    cache_status,
                    prompt_tokens,
                    completion_tokens,
                    cost_usd,
                    latency_ms,
                    status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.request_id,
                    timestamp,
                    entry.api_key_id,
                    entry.model,
                    entry.route,
                    entry.routed_to,
                    entry.route_reason,
                    entry.attempts,
                    entry.fallback_from,
                    entry.cache_status,
                    entry.prompt_tokens,
                    entry.completion_tokens,
                    entry.cost_usd,
                    entry.latency_ms,
                    entry.status,
                ),
            )

    def fetch_stats(
        self,
    ) -> list[tuple[str, str, str, str, int, int, float, str | None]]:
        """Fetch request log columns needed for /stats aggregation."""
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn, conn:
            return conn.execute(
                """
                SELECT model, route, routed_to, cache_status,
                       prompt_tokens, completion_tokens, cost_usd, fallback_from
                FROM request_logs
                """
            ).fetchall()
