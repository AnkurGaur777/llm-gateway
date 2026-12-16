import contextlib
import json
import math
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from ..providers.base import ProviderResult
from ..schemas import ChatRequest
from .base import CacheHit, is_storable

_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_.])-?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
)


class Embedder(Protocol):
    """Protocol for single-text embedding generators."""

    def embed(self, text: str) -> np.ndarray:
        """Return an L2-normalized 1D embedding vector for text."""
        ...


class SentenceTransformerEmbedder:
    """Lazy sentence-transformers embedder running on CPU."""

    def __init__(self, model_name: str) -> None:
        """Store model name without loading weights until first embed call."""
        self.model_name = model_name
        self._model: Any = None

    def embed(self, text: str) -> np.ndarray:
        """Load the sentence-transformers model lazily and embed one prompt."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device="cpu")
        vec = self._model.encode(
            [text],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        return np.asarray(vec, dtype=np.float32)


@dataclass(frozen=True)
class _SemanticEntry:
    row_id: int
    model: str
    routed_to: str
    prompt_text: str
    numbers: tuple[float, ...]
    response_text: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    created_at: float


def extract_numbers(text: str) -> tuple[float, ...]:
    """Extract sorted unique numbers from text, ignoring commas and currency symbols."""
    cleaned = text.replace("$", "")
    values: set[float] = set()
    for raw in _NUMBER_RE.findall(cleaned):
        try:
            num = float(raw.replace(",", ""))
        except ValueError:
            continue
        if math.isfinite(num):
            values.add(num)
    return tuple(sorted(values))


def _single_user_prompt(request: ChatRequest) -> str | None:
    if len(request.messages) != 1:
        return None
    msg = request.messages[0]
    if msg.role.strip().lower() != "user":
        return None
    text = msg.content.strip()
    return text if text else None


def _normalize_vector(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 0.0 else arr


class SemanticCache:
    """NumPy-indexed, SQLite-persisted semantic cache with numeric-equality guard."""

    def __init__(
        self,
        db_path: Path,
        embedding_model: str = "all-MiniLM-L6-v2",
        threshold: float = 0.78,
        ttl_s: float = 86400.0,
        max_entries: int = 10000,
        embedder: Embedder | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Initialize the semantic cache and load persisted vectors into memory."""
        self.db_path = db_path
        self.threshold = threshold
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self.embedder: Embedder = embedder or SentenceTransformerEmbedder(embedding_model)
        self.clock = clock
        self._entries: list[_SemanticEntry] = []
        self._matrix: np.ndarray | None = None
        self.init_db()

    def init_db(self) -> None:
        """Create semantic_cache table if missing and load unexpired entries into memory."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        now = self.clock()
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model TEXT NOT NULL,
                    routed_to TEXT NOT NULL DEFAULT '',
                    prompt_text TEXT NOT NULL,
                    numbers_json TEXT NOT NULL,
                    embedding BLOB NOT NULL,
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
                for row in conn.execute("PRAGMA table_info(semantic_cache)").fetchall()
            }
            if "routed_to" not in cols:
                conn.execute(
                    "ALTER TABLE semantic_cache ADD COLUMN routed_to TEXT NOT NULL DEFAULT ''"
                )
            if self.ttl_s > 0:
                conn.execute(
                    "DELETE FROM semantic_cache WHERE (? - created_at) >= ?",
                    (now, self.ttl_s),
                )
            rows = conn.execute(
                """
                SELECT id, model, routed_to, prompt_text, numbers_json, embedding,
                       response_text, finish_reason, prompt_tokens, completion_tokens,
                       created_at
                FROM semantic_cache
                ORDER BY created_at ASC, id ASC
                """
            ).fetchall()

        self._entries = []
        vectors: list[np.ndarray] = []
        for row in rows:
            nums = tuple(float(x) for x in json.loads(row[4]))
            vec = np.frombuffer(row[5], dtype=np.float32).copy()
            self._entries.append(
                _SemanticEntry(
                    row_id=int(row[0]),
                    model=str(row[1]),
                    routed_to=str(row[2]) or str(row[1]),
                    prompt_text=str(row[3]),
                    numbers=nums,
                    response_text=str(row[6]),
                    finish_reason=str(row[7]),
                    prompt_tokens=int(row[8]),
                    completion_tokens=int(row[9]),
                    created_at=float(row[10]),
                )
            )
            vectors.append(vec)

        self._matrix = np.vstack(vectors) if vectors else None

    def _evict_expired_in_memory(self, now: float) -> None:
        if self.ttl_s <= 0 or not self._entries:
            return
        keep_idx = [
            idx
            for idx, entry in enumerate(self._entries)
            if (now - entry.created_at) < self.ttl_s
        ]
        if len(keep_idx) == len(self._entries):
            return
        expired_ids = [
            entry.row_id
            for idx, entry in enumerate(self._entries)
            if idx not in set(keep_idx)
        ]
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.executemany(
                "DELETE FROM semantic_cache WHERE id = ?",
                [(row_id,) for row_id in expired_ids],
            )
        self._entries = [self._entries[idx] for idx in keep_idx]
        self._matrix = (
            self._matrix[keep_idx] if self._matrix is not None and keep_idx else None
        )

    def lookup(self, request: ChatRequest) -> CacheHit | None:
        """Return the highest-similarity valid match above threshold, or None."""
        prompt = _single_user_prompt(request)
        if prompt is None:
            return None

        now = self.clock()
        self._evict_expired_in_memory(now)
        if not self._entries or self._matrix is None:
            return None

        model = request.model or ""
        query_numbers = extract_numbers(prompt)
        candidate_indices = [
            idx
            for idx, entry in enumerate(self._entries)
            if entry.model == model and entry.numbers == query_numbers
        ]
        if not candidate_indices:
            return None

        query_vec = _normalize_vector(self.embedder.embed(prompt))
        sims = self._matrix[candidate_indices] @ query_vec
        best_pos = int(np.argmax(sims))
        best_sim = float(sims[best_pos])
        if best_sim < self.threshold:
            return None

        entry = self._entries[candidate_indices[best_pos]]
        return CacheHit(
            text=entry.response_text,
            finish_reason=entry.finish_reason,
            prompt_tokens=entry.prompt_tokens,
            completion_tokens=entry.completion_tokens,
            hit_type="semantic",
            similarity=best_sim,
            matched_prompt=entry.prompt_text,
            routed_to=entry.routed_to,
        )

    def store(
        self,
        request: ChatRequest,
        result: ProviderResult,
        routed_to: str | None = None,
    ) -> None:
        """Embed and persist a single-user-turn stop response into SQLite and memory."""
        prompt = _single_user_prompt(request)
        if prompt is None or not is_storable(result):
            return

        vec = _normalize_vector(self.embedder.embed(prompt))
        numbers = extract_numbers(prompt)
        model = request.model or ""
        resolved_routed_to = routed_to or model
        now = self.clock()

        with contextlib.closing(sqlite3.connect(self.db_path)) as conn, conn:
            cursor = conn.execute(
                """
                INSERT INTO semantic_cache (
                    model,
                    routed_to,
                    prompt_text,
                    numbers_json,
                    embedding,
                    response_text,
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model,
                    resolved_routed_to,
                    prompt,
                    json.dumps(list(numbers)),
                    vec.astype(np.float32).tobytes(),
                    result.text,
                    result.finish_reason,
                    result.prompt_tokens,
                    result.completion_tokens,
                    now,
                ),
            )
            row_id = int(cursor.lastrowid)
            if self.max_entries > 0:
                conn.execute(
                    """
                    DELETE FROM semantic_cache
                    WHERE id IN (
                        SELECT id FROM semantic_cache
                        ORDER BY created_at DESC, id DESC
                        LIMIT -1 OFFSET ?
                    )
                    """,
                    (self.max_entries,),
                )

        self._entries.append(
            _SemanticEntry(
                row_id=row_id,
                model=model,
                routed_to=resolved_routed_to,
                prompt_text=prompt,
                numbers=numbers,
                response_text=result.text,
                finish_reason=result.finish_reason,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                created_at=now,
            )
        )
        self._matrix = (
            vec.reshape(1, -1)
            if self._matrix is None
            else np.vstack([self._matrix, vec.reshape(1, -1)])
        )
        if self.max_entries > 0 and len(self._entries) > self.max_entries:
            overflow = len(self._entries) - self.max_entries
            self._entries = self._entries[overflow:]
            self._matrix = self._matrix[overflow:]
