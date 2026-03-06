"""SQLite database manager. Single DB for chunks, FTS5, embeddings, and cache."""
from __future__ import annotations

import re
import sqlite3
import struct
from pathlib import Path
from typing import Any

import numpy as np

from openrag.types import Chunk, Document


def _serialize_f32(v: np.ndarray) -> bytes:
    """Serialize a float32 numpy vector to bytes for sqlite-vec."""
    return struct.pack(f"{len(v)}f", *v.tolist())


class Store:
    """Manages the single SQLite database for a document collection."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self._conn: sqlite3.Connection | None = None
        self._embedding_dim: int | None = None

    # ── Connection lifecycle ─────────────────────────────────────────────

    def connect(self, embedding_dim: int = 384) -> None:
        """Open connection, load sqlite-vec extension, create tables."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")

        # Load sqlite-vec
        self._conn.enable_load_extension(True)
        import sqlite_vec

        sqlite_vec.load(self._conn)
        self._conn.enable_load_extension(False)

        self._embedding_dim = embedding_dim
        self._create_tables()

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @property
    def conn(self) -> sqlite3.Connection:
        assert self._conn is not None, "Call store.connect() first"
        return self._conn

    # ── Schema ───────────────────────────────────────────────────────────

    def _create_tables(self) -> None:
        c = self.conn
        c.executescript(f"""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                num_pages INTEGER DEFAULT 0,
                num_chunks INTEGER DEFAULT 0,
                size_bytes INTEGER DEFAULT 0,
                ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id INTEGER NOT NULL,
                text TEXT NOT NULL,
                raw_text TEXT,
                source TEXT NOT NULL,
                char_offset INTEGER DEFAULT 0,
                page_number INTEGER,
                FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
                USING fts5(text, content='chunks', content_rowid='id');

            CREATE TABLE IF NOT EXISTS cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_text TEXT NOT NULL,
                query_embedding BLOB NOT NULL,
                response TEXT NOT NULL,
                model_id TEXT NOT NULL DEFAULT '',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        # sqlite-vec table — check if exists first (virtual tables can't use IF NOT EXISTS)
        existing = c.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='vec_chunks'"
        ).fetchone()
        if not existing:
            c.execute(
                f"CREATE VIRTUAL TABLE vec_chunks USING vec0(embedding float[{self._embedding_dim}])"
            )

        # Migrate: add model_id column to cache if missing (existing DBs)
        cols = [row[1] for row in c.execute("PRAGMA table_info(cache)").fetchall()]
        if "model_id" not in cols:
            c.execute("ALTER TABLE cache ADD COLUMN model_id TEXT NOT NULL DEFAULT ''")

        # Migrate: add raw_text column to chunks if missing (existing DBs)
        chunk_cols = [row[1] for row in c.execute("PRAGMA table_info(chunks)").fetchall()]
        if "raw_text" not in chunk_cols:
            c.execute("ALTER TABLE chunks ADD COLUMN raw_text TEXT")

        c.commit()

    # ── Document operations ──────────────────────────────────────────────

    def insert_document(self, filename: str, num_pages: int, size_bytes: int) -> int:
        """Insert document metadata. Returns the document ID."""
        cur = self.conn.execute(
            "INSERT INTO documents (filename, num_pages, size_bytes) VALUES (?, ?, ?)",
            (filename, num_pages, size_bytes),
        )
        self.conn.commit()
        return cur.lastrowid  # type: ignore[return-value]

    def update_document_chunks(self, doc_id: int, num_chunks: int) -> None:
        self.conn.execute(
            "UPDATE documents SET num_chunks = ? WHERE id = ?", (num_chunks, doc_id)
        )
        self.conn.commit()

    def list_documents(self) -> list[Document]:
        rows = self.conn.execute(
            "SELECT id, filename, num_pages, num_chunks, size_bytes FROM documents"
        ).fetchall()
        return [Document(id=r[0], filename=r[1], num_pages=r[2], num_chunks=r[3], size_bytes=r[4]) for r in rows]

    def delete_document(self, doc_id: int) -> None:
        """Delete document and all its chunks/embeddings."""
        chunk_ids = [
            r[0] for r in self.conn.execute("SELECT id FROM chunks WHERE doc_id = ?", (doc_id,)).fetchall()
        ]
        if chunk_ids:
            placeholders = ",".join("?" for _ in chunk_ids)
            self.conn.execute(f"DELETE FROM vec_chunks WHERE rowid IN ({placeholders})", chunk_ids)
            self.conn.execute(f"DELETE FROM chunks_fts WHERE rowid IN ({placeholders})", chunk_ids)
        self.conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        self.conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        self.conn.commit()

    # ── Chunk operations ─────────────────────────────────────────────────

    def insert_chunks(self, doc_id: int, chunks: list[Chunk]) -> list[int]:
        """Batch insert chunks. Returns list of assigned chunk IDs."""
        ids = []
        for chunk in chunks:
            raw_text = chunk.metadata.get("raw_text") if chunk.metadata else None
            cur = self.conn.execute(
                "INSERT INTO chunks (doc_id, text, raw_text, source, char_offset, page_number) VALUES (?, ?, ?, ?, ?, ?)",
                (doc_id, chunk.text, raw_text, chunk.source, chunk.char_offset, chunk.page_number),
            )
            chunk_id = cur.lastrowid
            ids.append(chunk_id)
            # Sync to FTS5
            self.conn.execute(
                "INSERT INTO chunks_fts (rowid, text) VALUES (?, ?)",
                (chunk_id, chunk.text),
            )
        self.conn.commit()
        return ids

    def get_chunk(self, chunk_id: int) -> Chunk | None:
        row = self.conn.execute(
            "SELECT id, text, source, char_offset, page_number FROM chunks WHERE id = ?",
            (chunk_id,),
        ).fetchone()
        if row is None:
            return None
        return Chunk(id=row[0], text=row[1], source=row[2], char_offset=row[3], page_number=row[4])

    def get_chunks(self, chunk_ids: list[int]) -> dict[int, Chunk]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        rows = self.conn.execute(
            f"SELECT id, text, source, char_offset, page_number FROM chunks WHERE id IN ({placeholders})",
            chunk_ids,
        ).fetchall()
        return {
            r[0]: Chunk(id=r[0], text=r[1], source=r[2], char_offset=r[3], page_number=r[4])
            for r in rows
        }

    def get_neighbors(self, chunk_id: int, window: int = 1) -> list[Chunk]:
        """Get neighboring chunks (by ID order within same document).

        Returns up to `window` chunks before and after the given chunk,
        from the same document. Useful for expanding context at query time.
        """
        # Find the doc_id for this chunk
        row = self.conn.execute(
            "SELECT doc_id FROM chunks WHERE id = ?", (chunk_id,)
        ).fetchone()
        if row is None:
            return []
        doc_id = row[0]

        # Get chunks from same doc ordered by position
        rows = self.conn.execute(
            "SELECT id, text, source, char_offset, page_number FROM chunks "
            "WHERE doc_id = ? ORDER BY char_offset",
            (doc_id,),
        ).fetchall()

        # Find position of target chunk
        idx = None
        for i, r in enumerate(rows):
            if r[0] == chunk_id:
                idx = i
                break
        if idx is None:
            return []

        # Gather neighbors (excluding the target itself)
        start = max(0, idx - window)
        end = min(len(rows), idx + window + 1)
        neighbors = []
        for i in range(start, end):
            if i == idx:
                continue
            r = rows[i]
            neighbors.append(
                Chunk(id=r[0], text=r[1], source=r[2], char_offset=r[3], page_number=r[4])
            )
        return neighbors

    def get_all_chunk_ids(self) -> list[int]:
        return [r[0] for r in self.conn.execute("SELECT id FROM chunks ORDER BY id").fetchall()]

    def count_chunks(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]  # type: ignore[index]

    # ── Embedding operations (sqlite-vec) ────────────────────────────────

    def insert_embeddings(self, chunk_ids: list[int], embeddings: np.ndarray) -> None:
        """Store embeddings in sqlite-vec. embeddings shape: (N, dim)."""
        for cid, emb in zip(chunk_ids, embeddings):
            self.conn.execute(
                "INSERT INTO vec_chunks (rowid, embedding) VALUES (?, ?)",
                (cid, _serialize_f32(emb)),
            )
        self.conn.commit()

    def search_dense(self, query_embedding: np.ndarray, top_k: int = 100) -> list[tuple[int, float]]:
        """KNN search via sqlite-vec. Returns (chunk_id, distance) pairs."""
        rows = self.conn.execute(
            "SELECT rowid, distance FROM vec_chunks WHERE embedding MATCH ? ORDER BY distance LIMIT ?",
            (_serialize_f32(query_embedding), top_k),
        ).fetchall()
        return [(r[0], r[1]) for r in rows]

    # ── BM25 operations (FTS5) ───────────────────────────────────────────

    _STOP_WORDS = frozenset(
        "a an the is was were be been being am are has had have do does did "
        "will would shall should may might can could of in on at to for with "
        "by from as into through during about between after before above below "
        "and or but not no nor so yet both either neither each every all any "
        "this that these those it its he she they them his her their what which "
        "who whom how when where why if then than too also very much more most".split()
    )

    def search_bm25(self, query: str, top_k: int = 100) -> list[int]:
        """FTS5 BM25 search. Returns chunk IDs ordered by relevance."""
        safe_q = re.sub(r"[^\w\s]", " ", query)
        words = [w for w in safe_q.lower().split() if w not in self._STOP_WORDS and len(w) > 1]
        if not words:
            return []
        # Use OR between terms so chunks matching ANY term are found,
        # ranked by BM25 (chunks matching more terms score higher)
        safe_q = " OR ".join(words)
        try:
            rows = self.conn.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?",
                (safe_q, top_k),
            ).fetchall()
            return [r[0] for r in rows]
        except sqlite3.OperationalError:
            return []

    # ── Cache operations ─────────────────────────────────────────────────

    def get_cached_response(
        self, query_embedding: np.ndarray, threshold: float, model_id: str = "",
    ) -> str | None:
        """Check semantic cache. Only returns responses from the same model."""
        rows = self.conn.execute(
            "SELECT query_embedding, response FROM cache WHERE model_id = ?",
            (model_id,),
        ).fetchall()
        if not rows:
            return None

        best_sim = -1.0
        best_response = None
        q_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-10)

        for emb_bytes, response in rows:
            dim = len(emb_bytes) // 4
            cached_emb = np.array(struct.unpack(f"{dim}f", emb_bytes), dtype=np.float32)
            cached_norm = cached_emb / (np.linalg.norm(cached_emb) + 1e-10)
            sim = float(np.dot(q_norm, cached_norm))
            if sim > best_sim:
                best_sim = sim
                best_response = response

        if best_sim >= threshold:
            return best_response
        return None

    def store_cached_response(
        self, query_embedding: np.ndarray, query_text: str, response: str,
        model_id: str = "", max_entries: int = 10000,
    ) -> None:
        """Store a query-response pair in the semantic cache with LRU eviction."""
        self.conn.execute(
            "INSERT INTO cache (query_text, query_embedding, response, model_id) VALUES (?, ?, ?, ?)",
            (query_text, _serialize_f32(query_embedding), response, model_id),
        )
        # LRU eviction: delete oldest entries beyond max_entries
        count = self.conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
        if count > max_entries:
            excess = count - max_entries
            self.conn.execute(
                "DELETE FROM cache WHERE id IN (SELECT id FROM cache ORDER BY created_at ASC LIMIT ?)",
                (excess,),
            )
        self.conn.commit()

    def clear_cache(self, model_id: str | None = None) -> None:
        """Clear cache. If model_id given, only clear that model's entries."""
        if model_id is not None:
            self.conn.execute("DELETE FROM cache WHERE model_id = ?", (model_id,))
        else:
            self.conn.execute("DELETE FROM cache")
        self.conn.commit()

    # ── Utilities ────────────────────────────────────────────────────────

    def drop_all(self) -> None:
        """Drop all tables. Used for reindexing."""
        self.conn.executescript("""
            DROP TABLE IF EXISTS cache;
            DROP TABLE IF EXISTS vec_chunks;
            DROP TABLE IF EXISTS chunks_fts;
            DROP TABLE IF EXISTS chunks;
            DROP TABLE IF EXISTS documents;
        """)
        self._create_tables()
