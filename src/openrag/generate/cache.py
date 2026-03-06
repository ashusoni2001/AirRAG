"""Semantic cache for query-response pairs."""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from openrag.store import Store


@runtime_checkable
class SemanticCache(Protocol):
    """Protocol for semantic caching."""

    def lookup(self, query_embedding: np.ndarray) -> str | None:
        """Check cache. Returns cached response or None."""
        ...

    def store(self, query_embedding: np.ndarray, query_text: str, response: str) -> None:
        """Store query-response pair."""
        ...


class NoOpCache:
    """Always misses. Phase 2 placeholder."""

    def lookup(self, query_embedding: np.ndarray) -> str | None:
        return None

    def store(self, query_embedding: np.ndarray, query_text: str, response: str) -> None:
        pass


class SQLiteSemanticCache:
    """Real semantic cache backed by SQLite.

    Cache entries are scoped by model_id so switching models never
    returns stale answers from a different model.
    """

    def __init__(
        self, store: Store, threshold: float = 0.92,
        max_entries: int = 10000, model_id: str = "",
    ):
        self._store = store
        self._threshold = threshold
        self._max_entries = max_entries
        self._model_id = model_id

    def lookup(self, query_embedding: np.ndarray) -> str | None:
        return self._store.get_cached_response(
            query_embedding, self._threshold, model_id=self._model_id,
        )

    def store(self, query_embedding: np.ndarray, query_text: str, response: str) -> None:
        self._store.store_cached_response(
            query_embedding, query_text, response,
            model_id=self._model_id, max_entries=self._max_entries,
        )
