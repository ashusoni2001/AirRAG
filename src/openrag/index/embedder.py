"""Embedding model abstraction."""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Embedder(Protocol):
    """Protocol for embedding models. Any class with these methods works."""

    @property
    def dimension(self) -> int:
        """Embedding vector dimension (e.g., 384 for bge-small-en-v1.5)."""
        ...

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of texts. Returns (N, dim) float32 array, L2-normalized."""
        ...

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query. Returns (dim,) float32 array, L2-normalized."""
        ...


class FastEmbedEmbedder:
    """FastEmbed implementation of the Embedder protocol."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", cache_dir: str | None = None):
        from fastembed import TextEmbedding

        kwargs = {"model_name": model_name}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        self._model = TextEmbedding(**kwargs)

        # Determine dimension
        dummy = np.array(list(self._model.embed(["test"]))[0])
        self._dimension = len(dummy)

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed batch, L2-normalize."""
        embeddings = np.array(list(self._model.embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / (norms + 1e-10)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed single query, L2-normalize."""
        emb = np.array(list(self._model.embed([query]))[0], dtype=np.float32)
        return emb / (np.linalg.norm(emb) + 1e-10)
