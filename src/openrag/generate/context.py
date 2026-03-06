"""Context building strategies for LLM generation."""
from __future__ import annotations

import re
import string
from typing import Protocol, runtime_checkable

from openrag.types import RetrievedChunk


@runtime_checkable
class ContextBuilder(Protocol):
    """Protocol for context building strategies."""

    def build(self, query: str, chunks: list[RetrievedChunk]) -> str:
        """Build context string from retrieved chunks for the LLM prompt."""
        ...


class FullChunksContext:
    """Concatenate chunk texts verbatim, respecting a token budget.

    Adds chunks in rerank order until the character budget is reached.
    Rough rule: 1 token ~ 4 chars. Reserves space for system prompt + query + generation.
    """

    def __init__(self, max_context_chars: int = 0):
        # 0 = no limit (legacy behavior)
        self._max_chars = max_context_chars

    def build(self, query: str, chunks: list[RetrievedChunk]) -> str:
        if not self._max_chars:
            return "\n\n".join(rc.chunk.text for rc in chunks)

        parts: list[str] = []
        used = 0
        for rc in chunks:
            text = rc.chunk.text
            if used + len(text) > self._max_chars:
                # Fit what we can from this chunk
                remaining = self._max_chars - used
                if remaining > 200:
                    parts.append(text[:remaining])
                break
            parts.append(text)
            used += len(text) + 2  # +2 for "\n\n" separator
        return "\n\n".join(parts)


class KeySentencesContext:
    """Select sentences with highest keyword overlap. No model needed, fast."""

    def __init__(self, max_sentences: int = 4):
        self._max_sentences = max_sentences

    def build(self, query: str, chunks: list[RetrievedChunk]) -> str:
        query_words = set(
            query.lower().translate(str.maketrans("", "", string.punctuation)).split()
        )

        scored: list[tuple[int, str]] = []
        for rc in chunks:
            sents = re.split(r"(?<=[.!?])\s+", rc.chunk.text.strip())
            for s in sents:
                s = s.strip()
                if len(s) < 15:
                    continue
                s_words = set(
                    s.lower()
                    .translate(str.maketrans("", "", string.punctuation))
                    .split()
                )
                overlap = len(query_words & s_words)
                scored.append((overlap, s))

        scored.sort(reverse=True)
        selected = [s for _, s in scored[: self._max_sentences]]
        return " ".join(selected)


class FocusedSentencesContext:
    """Rerank individual sentences with FlashRank. Best quality."""

    def __init__(self, ranker: object, max_sentences: int = 6):
        self._ranker = ranker  # FlashRank Ranker instance
        self._max_sentences = max_sentences

    def build(self, query: str, chunks: list[RetrievedChunk]) -> str:
        from flashrank import RerankRequest

        all_sentences: list[str] = []
        for rc in chunks:
            sents = re.split(r"(?<=[.!?])\s+", rc.chunk.text.strip())
            all_sentences.extend(s.strip() for s in sents if len(s.strip()) > 15)

        if not all_sentences:
            return FullChunksContext().build(query, chunks)

        passages = [{"id": i, "text": s} for i, s in enumerate(all_sentences)]
        reranked = self._ranker.rerank(RerankRequest(query=query, passages=passages))

        top_indices = sorted(r["id"] for r in reranked[: self._max_sentences])
        selected = [all_sentences[i] for i in top_indices]
        return " ".join(selected)
