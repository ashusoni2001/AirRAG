"""Query expansion: bridges vocabulary mismatch between user queries and documents.

Two modes:
1. LLM-based (expensive): LLM generates 2-3 alternative phrasings. Best quality,
   but costs a full LLM inference (~1s GPU, ~3-5s CPU). Use on GPU or when latency allows.
2. Keyword-based (free): Morphological stemming + term reordering. Zero LLM cost,
   microseconds latency. Use on CPU or when latency is tight.
"""
from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openrag.generate.llm import LLM

log = logging.getLogger(__name__)

_EXPANSION_PROMPT = (
    "Generate {n} alternative search queries for the question below. "
    "Use different words and phrasing. Output ONLY the queries, one per line.\n\n"
    "Question: {query}\n\nAlternative queries:"
)


class QueryExpander:
    """LLM-based query expansion. Generates alternative phrasings via the LLM."""

    def __init__(self, llm: LLM, max_variants: int = 2):
        self._llm = llm
        self._max_variants = max_variants

    def expand(self, query: str) -> list[str]:
        """Return [original_query] + up to max_variants alternative queries."""
        try:
            messages = [
                {"role": "user", "content": _EXPANSION_PROMPT.format(
                    n=self._max_variants, query=query
                )},
            ]
            response = self._llm.generate(messages, max_tokens=80)
            variants = self._parse_variants(response.text)
            log.info(
                "LLM query expansion: %d variants for '%s'",
                len(variants), query[:50],
            )
            return [query] + variants[: self._max_variants]
        except Exception:
            log.warning("Query expansion failed, using original query only", exc_info=True)
            return [query]

    def _parse_variants(self, text: str) -> list[str]:
        lines = text.strip().split("\n")
        variants = []
        for line in lines:
            cleaned = re.sub(r"^\s*[\d]+[.)]\s*", "", line)
            cleaned = re.sub(r"^\s*[-*]\s*", "", cleaned)
            cleaned = cleaned.strip().strip('"').strip("'")
            if cleaned and len(cleaned) > 5:
                variants.append(cleaned)
        return variants


class KeywordQueryExpander:
    """Lightweight query expansion using morphological stemming. Zero LLM cost.

    Generates BM25-friendly query variants by:
    1. Extracting content words (remove stop words)
    2. Generating suffix-stripped stems (poor man's Porter stemmer)
    3. Building an expanded OR query from original + stems
    """

    _STOP_WORDS = frozenset(
        "a an the is was were be been being am are has had have do does did "
        "will would shall should may might can could of in on at to for with "
        "by from as into through during about between after before above below "
        "and or but not no nor so yet both either neither each every all any "
        "this that these those it its he she they them his her their what which "
        "who whom how when where why if then than too also very much more most "
        "i me my we our you your".split()
    )

    _SUFFIX_RULES = [
        (r"ying$", "y"), (r"ies$", "y"), (r"ied$", "y"),
        (r"ness$", ""), (r"ment$", ""), (r"tion$", "t"),
        (r"sion$", "d"), (r"ous$", ""),
        (r"ing$", ""), (r"ed$", ""), (r"er$", ""), (r"est$", ""),
        (r"ly$", ""), (r"s$", ""),
    ]

    def expand(self, query: str) -> list[str]:
        """Return [original_query, keyword_variant] — always exactly 2 queries."""
        words = re.findall(r"[a-zA-Z]+", query.lower())
        content_words = [w for w in words if w not in self._STOP_WORDS and len(w) > 2]

        if not content_words:
            return [query]

        # Generate stems for each content word
        expanded_terms = set(content_words)
        for word in content_words:
            stem = self._stem(word)
            if stem and len(stem) > 2 and stem != word:
                expanded_terms.add(stem)

        # Build a keyword-style query variant
        keyword_query = " ".join(sorted(expanded_terms))

        if keyword_query.lower().strip() == query.lower().strip():
            return [query]

        return [query, keyword_query]

    def _stem(self, word: str) -> str:
        """Simple suffix-stripping stemmer."""
        for pattern, replacement in self._SUFFIX_RULES:
            stemmed = re.sub(pattern, replacement, word)
            if stemmed != word and len(stemmed) > 2:
                return stemmed
        return word
