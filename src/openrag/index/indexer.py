"""Document indexer: parse, chunk, embed, store."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from openrag.config import OpenRAGConfig
from openrag.index.embedder import Embedder
from openrag.ingest.chunker import chunk_pages
from openrag.ingest.parser import count_pages, parse_document
from openrag.store import Store
from openrag.types import Document

if TYPE_CHECKING:
    from openrag.index.context_enricher import ContextEnricher

EMBED_BATCH_SIZE = 500


class Indexer:
    """Indexes documents into the store."""

    def __init__(
        self,
        config: OpenRAGConfig,
        store: Store,
        embedder: Embedder,
        context_enricher: ContextEnricher | None = None,
    ):
        self._config = config
        self._store = store
        self._embedder = embedder
        self._context_enricher = context_enricher

    def index_document(self, path: Path) -> Document:
        """Full pipeline: parse -> chunk -> embed -> store."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")

        num_pages = count_pages(path)
        size_bytes = path.stat().st_size
        doc_id = self._store.insert_document(path.name, num_pages, size_bytes)

        # Parse and chunk
        pages = parse_document(path)
        chunks = chunk_pages(pages, path.name, self._config.chunk)

        if not chunks:
            self._store.update_document_chunks(doc_id, 0)
            return Document(
                id=doc_id,
                filename=path.name,
                num_pages=num_pages,
                num_chunks=0,
                size_bytes=size_bytes,
            )

        # Contextual enrichment (if enabled)
        if self._context_enricher is not None:
            chunks = self._context_enricher.enrich(chunks)

        # Insert chunks (gets assigned IDs)
        chunk_ids = self._store.insert_chunks(doc_id, chunks)

        # Embed in batches
        texts = [c.text for c in chunks]
        for batch_start in range(0, len(texts), EMBED_BATCH_SIZE):
            batch_end = min(batch_start + EMBED_BATCH_SIZE, len(texts))
            batch_texts = texts[batch_start:batch_end]
            batch_ids = chunk_ids[batch_start:batch_end]
            embeddings = self._embedder.embed_texts(batch_texts)
            self._store.insert_embeddings(batch_ids, embeddings)

        self._store.update_document_chunks(doc_id, len(chunks))

        return Document(
            id=doc_id,
            filename=path.name,
            num_pages=num_pages,
            num_chunks=len(chunks),
            size_bytes=size_bytes,
        )

    def index_directory(
        self, dir_path: Path, extensions: tuple[str, ...] = (".pdf", ".docx")
    ) -> list[Document]:
        """Index all supported documents in a directory."""
        dir_path = Path(dir_path)
        docs = []
        for ext in extensions:
            for file_path in sorted(dir_path.glob(f"*{ext}")):
                doc = self.index_document(file_path)
                docs.append(doc)
        return docs
