"""Reranking abstraction and FlashRank implementation."""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from openrag.types import RetrievedChunk


@runtime_checkable
class Reranker(Protocol):
    """Protocol for reranking models."""

    def rerank(
        self, query: str, chunks: list[RetrievedChunk], top_k: int = 3
    ) -> list[RetrievedChunk]:
        """Rerank chunks by relevance to query. Returns top-k reranked."""
        ...


class FlashRankReranker:
    """FlashRank ONNX reranker (~4MB model)."""

    def __init__(self, model_name: str = "ms-marco-TinyBERT-L-2-v2"):
        from flashrank import Ranker

        self._ranker = Ranker(model_name=model_name)

    def rerank(
        self, query: str, chunks: list[RetrievedChunk], top_k: int = 3
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []

        from flashrank import RerankRequest

        passages = [{"id": rc.chunk.id, "text": rc.chunk.text} for rc in chunks]
        reranked = self._ranker.rerank(RerankRequest(query=query, passages=passages))

        chunk_map = {rc.chunk.id: rc.chunk for rc in chunks}
        return [
            RetrievedChunk(chunk=chunk_map[r["id"]], score=r["score"], rank=rank)
            for rank, r in enumerate(reranked[:top_k])
            if r["id"] in chunk_map
        ]


class NoOpReranker:
    """Pass-through reranker. Used when reranking is disabled."""

    def rerank(
        self, query: str, chunks: list[RetrievedChunk], top_k: int = 3
    ) -> list[RetrievedChunk]:
        return chunks[:top_k]
