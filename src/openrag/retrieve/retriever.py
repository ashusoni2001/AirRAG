"""Retrieval abstraction and hybrid BM25+Dense+RRF implementation."""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from openrag.config import RetrieverConfig
from openrag.store import Store
from openrag.types import Chunk, RetrievedChunk


@runtime_checkable
class Retriever(Protocol):
    """Protocol for retrieval backends."""

    def retrieve(
        self, query: str, query_embedding: np.ndarray, top_k: int = 20
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks relevant to query."""
        ...


class HybridRetriever:
    """BM25 + Dense + RRF fusion retriever."""

    def __init__(self, store: Store, config: RetrieverConfig):
        self._store = store
        self._config = config

    def retrieve(
        self, query: str, query_embedding: np.ndarray, top_k: int | None = None
    ) -> list[RetrievedChunk]:
        """
        1. BM25 search (FTS5)
        2. Dense search (sqlite-vec)
        3. RRF fusion
        4. Return top-k with scores
        """
        top_k = top_k or self._config.rerank_top_k

        bm25_ids = self._store.search_bm25(query, self._config.bm25_top_k)
        dense_results = self._store.search_dense(query_embedding, self._config.dense_top_k)
        dense_ids = [cid for cid, _ in dense_results]

        fused = self._rrf_fusion([bm25_ids, dense_ids], k=self._config.rrf_k)
        top_ids = [doc_id for doc_id, _ in fused[:top_k]]

        chunk_map = self._store.get_chunks(top_ids)

        results = []
        for rank, (doc_id, score) in enumerate(fused[:top_k]):
            if doc_id in chunk_map:
                results.append(
                    RetrievedChunk(chunk=chunk_map[doc_id], score=score, rank=rank)
                )
        return results

    @staticmethod
    def _rrf_fusion(
        results_lists: list[list[int]], k: int = 60
    ) -> list[tuple[int, float]]:
        """Reciprocal Rank Fusion. Returns (doc_id, score) sorted by score desc."""
        scores: dict[int, float] = {}
        for results in results_lists:
            for rank, doc_id in enumerate(results):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)
