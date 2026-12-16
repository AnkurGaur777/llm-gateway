import contextlib
import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Callable

from ..providers.base import ProviderResult
from ..schemas import ChatRequest
from .base import CacheHit, is_storable


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def build_exact_key(request: ChatRequest) -> str:
    """Build a SHA-256 cache key from normalized model, messages, temperature, and max_tokens."""
    normalized_messages = [
        {
            "role": _normalize_text(msg.role),
            "content": _normalize_text(msg.content),
        }
        for msg in request.messages
    ]
    temperature = 0.0 if request.temperature is None else float(request.temperature)
    payload = {
        "model": request.model or "",
        "messages": normalized_messages,
        "temperature": temperature,
        "max_tokens": request.max_tokens,
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ExactCache:
    """SQLite-backed exact-match response cache with TTL and max-entries eviction."""

    def __init__(
        self,
        db_path: Path,
        ttl_s: float = 86400.0,
        max_entries: int = 10000,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Initialize the exact cache and ensure its SQLite table exists."""
        self.db_path = db_path
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self.clock = clock
        self.init_db()

    def init_db(self) -> None:
        """Create the exact_cache table if it does not already exist."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS exact_cache (
                    cache_key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    routed_to TEXT NOT NULL DEFAULT '',
                    response_text TEXT NOT NULL,
                    finish_reason TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            cols = {
                row[1]
                for row in conn.execute("PRAGMA table_info(exact_cache)").fetchall()
            }
            if "routed_to" not in cols:
                conn.execute(
                    "ALTER TABLE exact_cache ADD COLUMN routed_to TEXT NOT NULL DEFAULT ''"
                )

    def lookup(self, request: ChatRequest) -> CacheHit | None:
        """Return an unexpired exact cache hit for request, or None."""
        cache_key = build_exact_key(request)
        now = self.clock()
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn, conn:
            row = conn.execute(
                """
                SELECT response_text, finish_reason, prompt_tokens, completion_tokens,
                       created_at, routed_to
                FROM exact_cache
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            if self.ttl_s > 0 and (now - float(row[4])) >= self.ttl_s:
                conn.execute("DELETE FROM exact_cache WHERE cache_key = ?", (cache_key,))
                return None

        return CacheHit(
            text=str(row[0]),
            finish_reason=str(row[1]),
            prompt_tokens=int(row[2]),
            completion_tokens=int(row[3]),
            hit_type="exact",
            similarity=None,
            routed_to=str(row[5]) or (request.model or ""),
        )

    def store(
        self,
        request: ChatRequest,
        result: ProviderResult,
        routed_to: str | None = None,
    ) -> None:
        """Store a completed stop response and evict oldest entries past max_entries."""
        if not is_storable(result):
            return

        cache_key = build_exact_key(request)
        resolved_routed_to = routed_to or (request.model or "")
        now = self.clock()
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO exact_cache (
                    cache_key,
                    model,
                    routed_to,
                    response_text,
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    request.model or "",
                    resolved_routed_to,
                    result.text,
                    result.finish_reason,
                    result.prompt_tokens,
                    result.completion_tokens,
                    now,
                ),
            )
            if self.max_entries > 0:
                conn.execute(
                    """
                    DELETE FROM exact_cache
                    WHERE cache_key IN (
                        SELECT cache_key FROM exact_cache
                        ORDER BY created_at DESC, rowid DESC
                        LIMIT -1 OFFSET ?
                    )
                    """,
                    (self.max_entries,),
                )
