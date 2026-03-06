"""Document parsing: PDF and DOCX to raw text pages."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator


@dataclass(frozen=True, slots=True)
class ParsedPage:
    """A single page from a parsed document."""

    page_number: int
    text: str
    chapter: str = ""  # detected chapter/section heading for this page


def detect_chapters_pdf(path: Path) -> dict[int, str]:
    """Pre-scan PDF to detect chapter headings using font size heuristics.

    Returns {page_number: chapter_heading} mapping. Only pages where a new
    chapter/section begins will have entries.
    """
    import pdfplumber

    # Pass 1: collect font size distribution to find body text size
    size_counter: Counter[float] = Counter()
    sample_pages = 50  # sample first 50 pages to determine body font size

    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages[:sample_pages]:
            try:
                chars = page.chars
                for c in chars:
                    if c.get("text", "").strip():
                        size_counter[round(float(c.get("size", 0)), 1)] += 1
            except Exception:
                pass
            page.flush_cache()

    if not size_counter:
        return {}

    body_size = size_counter.most_common(1)[0][0]
    heading_threshold = body_size * 1.15  # 15% larger = heading

    # Pass 2: find headings
    chapters: dict[int, str] = {}

    # Also try regex-based detection for chapter patterns
    chapter_re = re.compile(
        r"^(?:CHAPTER|Chapter|PART|Part|BOOK|Book|VOLUME|Volume)"
        r"[\s.:—\-]+[\dIVXLCDMivxlcdm]+[.\s]*(.*)$",
        re.MULTILINE,
    )

    with pdfplumber.open(str(path)) as pdf:
        for i, page in enumerate(pdf.pages):
            page_num = i + 1
            text = page.extract_text() or ""

            # Method 1: Font size detection
            try:
                chars = page.chars
                # Group chars into lines by y-position
                lines_by_y: dict[float, list] = {}
                for c in chars:
                    y = round(float(c.get("top", 0)), 0)
                    lines_by_y.setdefault(y, []).append(c)

                for y in sorted(lines_by_y.keys())[:5]:  # check top 5 lines
                    line_chars = lines_by_y[y]
                    if not line_chars:
                        continue
                    avg_size = sum(float(c.get("size", 0)) for c in line_chars) / len(line_chars)
                    if avg_size >= heading_threshold:
                        heading = "".join(c.get("text", "") for c in line_chars).strip()
                        if heading and len(heading) > 2 and len(heading) < 100:
                            chapters[page_num] = heading
                            break
            except Exception:
                pass

            # Method 2: Regex fallback for "CHAPTER X" patterns
            if page_num not in chapters:
                match = chapter_re.search(text[:300])  # only first 300 chars
                if match:
                    full_match = match.group(0).strip()
                    if len(full_match) < 100:
                        chapters[page_num] = full_match

            page.flush_cache()

    return chapters


def parse_pdf(path: Path) -> Iterator[ParsedPage]:
    """Parse PDF page by page with chapter detection. Yields lazily."""
    import pdfplumber

    # Detect chapters first (fast pre-scan)
    chapters = detect_chapters_pdf(path)

    current_chapter = ""
    with pdfplumber.open(str(path)) as pdf:
        for i, page in enumerate(pdf.pages):
            page_num = i + 1
            text = page.extract_text() or ""
            if page_num in chapters:
                current_chapter = chapters[page_num]
            page.flush_cache()
            yield ParsedPage(page_number=page_num, text=text, chapter=current_chapter)


def parse_docx(path: Path) -> Iterator[ParsedPage]:
    """Parse DOCX. Yields a single 'page' (DOCX has no page concept)."""
    from docx import Document as DocxDocument

    doc = DocxDocument(str(path))
    full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    yield ParsedPage(page_number=1, text=full_text)


def parse_document(path: Path) -> Iterator[ParsedPage]:
    """Dispatch to correct parser based on file extension."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        yield from parse_pdf(path)
    elif suffix in (".docx", ".doc"):
        yield from parse_docx(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


def count_pages(path: Path) -> int:
    """Count pages without loading full content."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        import pdfplumber

        with pdfplumber.open(str(path)) as pdf:
            return len(pdf.pages)
    return 1  # DOCX has no page concept
