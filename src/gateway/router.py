import re
from pathlib import Path
from typing import Any, Literal, Protocol

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from .cache.semantic import Embedder, SentenceTransformerEmbedder

RouteTarget = Literal["local", "hosted"]

_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_.])-?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
)


class Router(Protocol):
    """Protocol for prompt routing policies."""

    def route(self, prompt: str) -> tuple[RouteTarget, str]:
        """Return ('local' or 'hosted', reason) for a user prompt."""
        ...


class AlwaysLocalRouter:
    """Router that sends every request to the local model."""

    def route(self, prompt: str) -> tuple[RouteTarget, str]:
        """Route every prompt to local."""
        return "local", "always_local"


class AlwaysHostedRouter:
    """Router that sends every request to the hosted model."""

    def route(self, prompt: str) -> tuple[RouteTarget, str]:
        """Route every prompt to hosted."""
        return "hosted", "always_hosted"


class RuleRouter:
    """Heuristic router detecting multi-step math or reasoning prompts."""

    def __init__(
        self,
        min_numbers: int = 2,
        keywords: list[str] | tuple[str, ...] = (),
        max_prompt_chars: int = 400,
    ) -> None:
        """Initialize routing thresholds and reasoning keyword list."""
        self.min_numbers = min_numbers
        self.keywords = tuple(kw.strip().lower() for kw in keywords if kw.strip())
        self.max_prompt_chars = max_prompt_chars
        self._keyword_re = (
            re.compile(
                r"\b(" + "|".join(re.escape(kw) for kw in self.keywords) + r")\b"
            )
            if self.keywords
            else None
        )

    @classmethod
    def from_config(cls, router_cfg: dict[str, Any]) -> "RuleRouter":
        """Construct a RuleRouter from the router section of settings.yaml."""
        return cls(
            min_numbers=int(router_cfg["min_numbers"]),
            keywords=list(router_cfg["keywords"]),
            max_prompt_chars=int(router_cfg["max_prompt_chars"]),
        )

    def route(self, prompt: str) -> tuple[RouteTarget, str]:
        """Route to hosted if prompt has enough numbers, reasoning keywords, or length."""
        numbers = _NUMBER_RE.findall(prompt.replace("$", ""))
        if len(numbers) >= self.min_numbers:
            return "hosted", f"numbers>={self.min_numbers}"

        if self._keyword_re is not None:
            match = self._keyword_re.search(prompt.lower())
            if match is not None:
                return "hosted", f"keyword:{match.group(1)}"

        if len(prompt) > self.max_prompt_chars:
            return "hosted", f"length>{self.max_prompt_chars}"

        return "local", "default_local"


def _normalize_vector(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 0.0 else arr


class EmbeddingRouter:
    """Logistic regression router over normalized sentence-transformer embeddings."""

    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        threshold: float = 0.5,
        embedder: Embedder | None = None,
        random_state: int = 42,
    ) -> None:
        """Initialize the embedding router with lazy model loading."""
        self.embedding_model = embedding_model
        self.threshold = threshold
        self.embedder: Embedder = embedder or SentenceTransformerEmbedder(
            embedding_model
        )
        self.random_state = random_state
        self._classifier: LogisticRegression | None = None

    def _embed_matrix(self, prompts: list[str]) -> np.ndarray:
        return np.vstack([_normalize_vector(self.embedder.embed(p)) for p in prompts])

    def fit(self, examples: list[tuple[str, bool]]) -> "EmbeddingRouter":
        """Train logistic regression from (prompt, needs_hosted) pairs."""
        if not examples:
            raise ValueError("Training examples must not be empty")
        prompts = [prompt for prompt, _ in examples]
        labels = np.array([1 if flag else 0 for _, flag in examples], dtype=int)
        if len(set(labels.tolist())) < 2:
            raise ValueError("Training examples must contain both classes")

        features = self._embed_matrix(prompts)
        clf = LogisticRegression(max_iter=1000, random_state=self.random_state)
        clf.fit(features, labels)
        self._classifier = clf
        return self

    def predict_proba(self, prompt: str) -> float:
        """Return predicted probability that prompt needs the hosted model."""
        if self._classifier is None:
            raise RuntimeError("EmbeddingRouter must be fitted before routing")
        vec = _normalize_vector(self.embedder.embed(prompt)).reshape(1, -1)
        return float(self._classifier.predict_proba(vec)[0, 1])

    def route(self, prompt: str) -> tuple[RouteTarget, str]:
        """Route prompt to hosted or local using the trained classifier."""
        prob = self.predict_proba(prompt)
        if prob >= self.threshold:
            return "hosted", f"embedding_p={prob:.2f}"
        return "local", f"embedding_p={prob:.2f}"

    def save(self, path: Path) -> None:
        """Persist trained classifier and metadata with joblib."""
        if self._classifier is None:
            raise RuntimeError("Cannot save an unfitted EmbeddingRouter")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "classifier": self._classifier,
                "embedding_model": self.embedding_model,
                "threshold": self.threshold,
                "random_state": self.random_state,
            },
            path,
        )

    @classmethod
    def load(
        cls, path: Path, embedder: Embedder | None = None
    ) -> "EmbeddingRouter":
        """Load a persisted EmbeddingRouter from a joblib file."""
        payload = joblib.load(path)
        router = cls(
            embedding_model=str(payload["embedding_model"]),
            threshold=float(payload["threshold"]),
            embedder=embedder,
            random_state=int(payload.get("random_state", 42)),
        )
        router._classifier = payload["classifier"]
        return router
