"""Contextual Retrieval: enrich chunks with LLM-generated context prefixes.

At indexing time, each chunk gets a short description prepended that explains
what it's about and where it fits in the document. This bridges the vocabulary
gap between user queries and passage text, improving both BM25 and dense retrieval.

Reference: https://www.anthropic.com/news/contextual-retrieval
"""
from __future__ import annotations

import logging
import time
from dataclasses import replace

from openrag.config import ContextualRetrievalConfig
from openrag.generate.llm import LLM
from openrag.types import Chunk

log = logging.getLogger(__name__)


class ContextEnricher:
    """Generates contextual prefixes for chunks using an LLM.

    For each chunk, builds a prompt with surrounding chunks as context,
    asks the LLM for a 1-2 sentence description, and prepends it to the
    chunk text. The original text is preserved in chunk.metadata["raw_text"].
    """

    def __init__(self, llm: LLM, config: ContextualRetrievalConfig):
        self._llm = llm
        self._config = config

    def enrich(self, chunks: list[Chunk]) -> list[Chunk]:
        """Enrich all chunks with contextual prefixes. Returns new Chunk list."""
        if not chunks:
            return chunks

        total = len(chunks)
        enriched: list[Chunk] = []
        start_time = time.perf_counter()

        log.info("Starting context enrichment for %d chunks...", total)

        for i, chunk in enumerate(chunks):
            context_window = self._build_context_window(chunks, i)
            prefix = self._generate_prefix(context_window, chunk.text)

            # Build enriched text: "prefix | original_text"
            if prefix:
                enriched_text = f"{prefix}{self._config.separator}{chunk.text}"
            else:
                enriched_text = chunk.text

            # Store raw_text in metadata for DB persistence
            new_metadata = dict(chunk.metadata) if chunk.metadata else {}
            new_metadata["raw_text"] = chunk.text

            # Chunk is frozen, so use dataclasses.replace
            enriched.append(replace(chunk, text=enriched_text, metadata=new_metadata))

            # Progress logging every 50 chunks
            if (i + 1) % 50 == 0 or i == total - 1:
                elapsed = time.perf_counter() - start_time
                rate = (i + 1) / elapsed if elapsed > 0 else 0
                remaining = (total - i - 1) / rate if rate > 0 else 0
                log.info(
                    "Context enrichment: %d/%d chunks (%.1f chunks/s, ~%.0fs remaining)",
                    i + 1, total, rate, remaining,
                )

        elapsed_total = time.perf_counter() - start_time
        log.info("Context enrichment complete: %d chunks in %.1fs", total, elapsed_total)
        return enriched

    def _build_context_window(self, chunks: list[Chunk], index: int) -> str:
        """Build the surrounding context for a chunk at the given index."""
        w = self._config.context_window
        start = max(0, index - w)
        end = min(len(chunks), index + w + 1)

        parts = []
        for i in range(start, end):
            if i == index:
                parts.append(f"[CURRENT CHUNK]\n{chunks[i].text}")
            else:
                parts.append(f"[SURROUNDING]\n{chunks[i].text}")

        return "\n\n---\n\n".join(parts)

    def _generate_prefix(self, context_window: str, chunk_text: str) -> str:
        """Ask the LLM to generate a contextual prefix for a chunk."""
        messages = [
            {"role": "system", "content": self._config.system_prompt},
            {
                "role": "user",
                "content": (
                    f"Here is a chunk from a document along with its surrounding context.\n\n"
                    f"{context_window}\n\n"
                    f"Write a brief 1-2 sentence contextual description for the [CURRENT CHUNK]."
                ),
            },
        ]
        try:
            response = self._llm.generate(messages, max_tokens=self._config.max_context_tokens)
            return response.text.strip()
        except Exception:
            log.warning("Failed to generate context for chunk, using raw text", exc_info=True)
            return ""
