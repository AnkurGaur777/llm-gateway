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
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_request_logs_key_ts
                ON request_logs (api_key_id, timestamp)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS key_rejections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    api_key_id TEXT NOT NULL,
                    reason TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_key_rejections_key_ts
                ON key_rejections (api_key_id, timestamp)
                """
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

    def log_rejection(
        self, api_key_id: str, reason: str, timestamp: str | None = None
    ) -> None:
        """Record a rejected 429 request for persistent daily rejection counts."""
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute(
                """
                INSERT INTO key_rejections (timestamp, api_key_id, reason)
                VALUES (?, ?, ?)
                """,
                (ts, api_key_id, reason),
            )

    def fetch_daily_key_summary(
        self, day_start: str, next_day_start: str
    ) -> dict[str, dict[str, float | int]]:
        """Return per-key spend and request/cache/downgrade/rejection counts for a UTC day."""
        summary: dict[str, dict[str, float | int]] = {}
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn, conn:
            log_rows = conn.execute(
                """
                SELECT
                    api_key_id,
                    COUNT(*),
                    COALESCE(SUM(cost_usd), 0.0),
                    COALESCE(SUM(CASE WHEN cache_status IN ('exact_hit', 'semantic_hit') THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN route = 'budget_downgrade' THEN 1 ELSE 0 END), 0)
                FROM request_logs
                WHERE timestamp >= ? AND timestamp < ?
                GROUP BY api_key_id
                """,
                (day_start, next_day_start),
            ).fetchall()
            for key_id, count, spent, cache_hits, downgrades in log_rows:
                summary[str(key_id)] = {
                    "completed_requests": int(count),
                    "spent_usd": float(spent),
                    "cache_hits": int(cache_hits),
                    "downgrades": int(downgrades),
                    "rejected": 0,
                }

            rej_rows = conn.execute(
                """
                SELECT api_key_id, COUNT(*)
                FROM key_rejections
                WHERE timestamp >= ? AND timestamp < ?
                GROUP BY api_key_id
                """,
                (day_start, next_day_start),
            ).fetchall()
            for key_id, rej_count in rej_rows:
                entry = summary.setdefault(
                    str(key_id),
                    {
                        "completed_requests": 0,
                        "spent_usd": 0.0,
                        "cache_hits": 0,
                        "downgrades": 0,
                        "rejected": 0,
                    },
                )
                entry["rejected"] = int(rej_count)
        return summary

    def fetch_key_aggregates(self) -> dict[str, dict[str, float | int]]:
        """Return all-time per-key aggregate totals across logs and rejections."""
        summary: dict[str, dict[str, float | int]] = {}
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn, conn:
            log_rows = conn.execute(
                """
                SELECT
                    api_key_id,
                    COUNT(*),
                    COALESCE(SUM(cost_usd), 0.0),
                    COALESCE(SUM(CASE WHEN cache_status IN ('exact_hit', 'semantic_hit') THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN route = 'budget_downgrade' THEN 1 ELSE 0 END), 0)
                FROM request_logs
                GROUP BY api_key_id
                """
            ).fetchall()
            for key_id, count, spent, cache_hits, downgrades in log_rows:
                summary[str(key_id)] = {
                    "completed_requests": int(count),
                    "cost_usd": float(spent),
                    "cache_hits": int(cache_hits),
                    "downgrades": int(downgrades),
                    "rejected": 0,
                }

            rej_rows = conn.execute(
                """
                SELECT api_key_id, COUNT(*)
                FROM key_rejections
                GROUP BY api_key_id
                """
            ).fetchall()
            for key_id, rej_count in rej_rows:
                entry = summary.setdefault(
                    str(key_id),
                    {
                        "completed_requests": 0,
                        "cost_usd": 0.0,
                        "cache_hits": 0,
                        "downgrades": 0,
                        "rejected": 0,
                    },
                )
                entry["rejected"] = int(rej_count)
        return summary
