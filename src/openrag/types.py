"""Shared data types for the OpenRAG pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class Chunk:
    """A text chunk from a parsed document."""

    id: int
    text: str
    source: str  # filename
    char_offset: int = 0
    page_number: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A chunk with retrieval scores attached."""

    chunk: Chunk
    score: float
    rank: int


@dataclass(slots=True)
class QueryResult:
    """Complete result from pipeline.query()."""

    answer: str
    chunks: list[RetrievedChunk]
    timings: dict[str, float]  # component -> milliseconds
    from_cache: bool = False
    token_usage: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Document:
    """Metadata about an ingested document."""

    id: int
    filename: str
    num_pages: int
    num_chunks: int
    size_bytes: int
