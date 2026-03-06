"""Text chunking with semchunk (sentence-aware) and page/chapter metadata."""
from __future__ import annotations

import re
from typing import Iterator

import semchunk

from openrag.config import ChunkConfig
from openrag.ingest.parser import ParsedPage
from openrag.types import Chunk


def _char_counter(text: str) -> int:
    """Token counter that uses character count (semchunk needs a callable)."""
    return len(text)


def chunk_text(
    text: str,
    source: str,
    config: ChunkConfig,
    page_number: int | None = None,
) -> list[Chunk]:
    """Split text into chunks using semchunk (sentence-boundary aware)."""
    if len(text.strip()) < config.min_chunk_length:
        return []

    raw_chunks = semchunk.chunk(
        text,
        chunk_size=config.chunk_size,
        token_counter=_char_counter,
        memoize=False,
    )

    chunks = []
    offset = 0
    for raw in raw_chunks:
        raw = raw.strip()
        if len(raw) < config.min_chunk_length:
            offset += len(raw)
            continue
        # Track approximate char offset
        pos = text.find(raw, offset)
        if pos == -1:
            pos = offset
        chunks.append(
            Chunk(
                id=0,
                text=raw,
                source=source,
                char_offset=pos,
                page_number=page_number,
            )
        )
        offset = pos + len(raw)

    return chunks


def chunk_pages(
    pages: Iterator[ParsedPage],
    source: str,
    config: ChunkConfig,
) -> list[Chunk]:
    """Chunk a document page-by-page, preserving page numbers and chapter info.

    Uses semchunk for sentence-boundary-aware splitting. Each chunk is prefixed
    with [Page X | Chapter Y] so both BM25 and dense search can leverage
    structural metadata.
    """
    # Skip patterns — boilerplate pages that pollute retrieval
    _SKIP_PATTERNS = re.compile(
        r"(?:^|\n)\s*(?:SYNOPSIS|TABLE OF CONTENTS|CONTENTS|INDEX)\b",
        re.IGNORECASE,
    )

    # Buffer accumulates text across pages so chunks can span page boundaries
    buffer = ""
    page_boundaries: list[tuple[int, int]] = []  # (char_offset, page_number)
    chapter_map: dict[int, str] = {}  # page_number -> chapter heading

    for page in pages:
        text = page.text.strip()
        if not text:
            continue
        # Skip boilerplate pages (synopsis, TOC) that pollute retrieval
        if _SKIP_PATTERNS.search(text[:200]):
            continue
        page_boundaries.append((len(buffer), page.page_number))
        if hasattr(page, "chapter") and page.chapter:
            chapter_map[page.page_number] = page.chapter
        buffer += text + "\n"

    if not buffer.strip():
        return []

    # Use semchunk for smart sentence-boundary splitting
    raw_chunks = semchunk.chunk(
        buffer,
        chunk_size=config.chunk_size,
        token_counter=_char_counter,
        memoize=False,
    )

    all_chunks: list[Chunk] = []
    offset = 0

    for raw in raw_chunks:
        raw = raw.strip()
        if len(raw) < config.min_chunk_length:
            offset += len(raw)
            continue

        # Find position in buffer
        pos = buffer.find(raw, max(0, offset - 50))
        if pos == -1:
            pos = offset
        offset = pos + len(raw)

        # Determine page and chapter
        page_num = _find_page_number(pos, page_boundaries)
        chapter = _find_chapter(page_num, chapter_map)

        # Prefix with structural metadata
        if chapter:
            prefixed_text = f"[Page {page_num} | {chapter}] {raw}"
        else:
            prefixed_text = f"[Page {page_num}] {raw}"

        all_chunks.append(
            Chunk(
                id=0,
                text=prefixed_text,
                source=source,
                char_offset=pos,
                page_number=page_num,
            )
        )

    return all_chunks


def _find_page_number(
    char_offset: int, boundaries: list[tuple[int, int]]
) -> int:
    """Find which page a character offset falls in."""
    page_num = 1
    for boundary_offset, pn in boundaries:
        if boundary_offset > char_offset:
            break
        page_num = pn
    return page_num


def _find_chapter(page_num: int, chapter_map: dict[int, str]) -> str:
    """Find the current chapter heading for a given page number."""
    if not chapter_map:
        return ""
    current = ""
    for pg in sorted(chapter_map.keys()):
        if pg > page_num:
            break
        current = chapter_map[pg]
    return current
