"""
Experiment 2: Embedding + Retrieval
====================================
Tests bge-small-en-v1.5 embedding speed and compares retrieval strategies:
  - BM25-only (SQLite FTS5)
  - Dense-only (brute-force cosine similarity)
  - Hybrid (Reciprocal Rank Fusion)

Requires: PDF documents in data/corpus/

Usage:
  python -m experiments.exp02_embedding_retrieval
  python -m experiments.exp02_embedding_retrieval --embedding-model BAAI/bge-small-en-v1.5
"""

import argparse
import sqlite3
import re
import gc
from pathlib import Path

import numpy as np

from experiments.common import (
    CORPUS_DIR,
    DATA_DIR,
    get_memory_usage_mb,
    print_table,
    save_results,
    timer,
)

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 512  # characters (roughly ~128 tokens)
CHUNK_OVERLAP = 64


# ─── Document Parsing + Chunking ────────────────────────────────────────────

def parse_and_chunk_corpus(corpus_dir: Path) -> list[dict]:
    """Parse all PDFs and DOCX in corpus_dir, return chunked text."""
    import pdfplumber

    chunks = []
    chunk_id = 0
    files_processed = 0

    # PDFs
    for pdf_path in sorted(corpus_dir.glob("*.pdf")):
        print(f"  Parsing: {pdf_path.name}")
        with timer(f"parse_{pdf_path.name}") as t:
            full_text = ""
            with pdfplumber.open(str(pdf_path)) as pdf:
                for page in pdf.pages:
                    text = page.extract_text() or ""
                    full_text += text + "\n"
                    page.flush_cache()

        print(f"    {len(full_text)} chars in {t.duration_ms:.0f}ms")

        for start in range(0, len(full_text), CHUNK_SIZE - CHUNK_OVERLAP):
            chunk_text = full_text[start:start + CHUNK_SIZE].strip()
            if len(chunk_text) < 50:
                continue
            chunks.append({
                "id": chunk_id,
                "text": chunk_text,
                "source": pdf_path.name,
                "char_offset": start,
            })
            chunk_id += 1
        files_processed += 1

    # DOCX
    try:
        from docx import Document as DocxDocument
        for docx_path in sorted(corpus_dir.glob("*.docx")):
            print(f"  Parsing: {docx_path.name}")
            doc = DocxDocument(str(docx_path))
            full_text = "\n".join(p.text for p in doc.paragraphs)

            for start in range(0, len(full_text), CHUNK_SIZE - CHUNK_OVERLAP):
                chunk_text = full_text[start:start + CHUNK_SIZE].strip()
                if len(chunk_text) < 50:
                    continue
                chunks.append({
                    "id": chunk_id,
                    "text": chunk_text,
                    "source": docx_path.name,
                    "char_offset": start,
                })
                chunk_id += 1
            files_processed += 1
    except ImportError:
        print("  python-docx not installed, skipping DOCX files")

    print(f"  Total: {len(chunks)} chunks from {files_processed} files")
    return chunks


# ─── Embedding ───────────────────────────────────────────────────────────────

def benchmark_embedding(chunks: list[dict], model_name: str) -> tuple[list[np.ndarray], dict]:
    """Embed all chunks, measure speed and memory."""
    from fastembed import TextEmbedding

    print(f"\n  Loading embedding model: {model_name}")
    mem_before = get_memory_usage_mb()

    with timer("model_load") as t_load:
        model = TextEmbedding(model_name)
    mem_after_load = get_memory_usage_mb()

    texts = [c["text"] for c in chunks]
    print(f"  Embedding {len(texts)} chunks...")

    with timer("embed_all") as t_embed:
        embeddings = list(model.embed(texts))

    mem_after_embed = get_memory_usage_mb()

    # Also benchmark single-query embedding (the hot path)
    query_times = []
    test_queries = [
        "What is the total revenue?",
        "How many employees does the company have?",
        "What is the refund policy?",
        "Summarize the key findings.",
        "What are the risk factors?",
    ]
    for q in test_queries:
        with timer(f"query_{q[:20]}") as t_q:
            _ = list(model.embed([q]))[0]
        query_times.append(t_q.duration_ms)

    stats = {
        "model_name": model_name,
        "model_load_ms": round(t_load.duration_ms, 1),
        "model_ram_mb": round(mem_after_load - mem_before, 1),
        "total_chunks": len(chunks),
        "embedding_dim": len(embeddings[0]),
        "total_embed_ms": round(t_embed.duration_ms, 1),
        "ms_per_chunk": round(t_embed.duration_ms / len(chunks), 2),
        "chunks_per_sec": round(len(chunks) / (t_embed.duration_ms / 1000), 1),
        "embedding_ram_mb": round(mem_after_embed - mem_after_load, 1),
        "query_embed_avg_ms": round(sum(query_times) / len(query_times), 2),
        "query_embed_min_ms": round(min(query_times), 2),
        "query_embed_max_ms": round(max(query_times), 2),
    }

    return embeddings, model, stats


# ─── BM25 Index ──────────────────────────────────────────────────────────────

def build_bm25_index(db_path: str, chunks: list[dict]) -> sqlite3.Connection:
    """Build SQLite FTS5 BM25 index."""
    conn = sqlite3.connect(db_path)
    conn.execute("DROP TABLE IF EXISTS chunks")
    conn.execute("DROP TABLE IF EXISTS chunks_fts")
    conn.execute("""
        CREATE TABLE chunks (
            id INTEGER PRIMARY KEY,
            text TEXT NOT NULL,
            source TEXT
        )
    """)
    conn.execute("""
        CREATE VIRTUAL TABLE chunks_fts USING fts5(text, content='chunks', content_rowid='id')
    """)

    for c in chunks:
        conn.execute("INSERT INTO chunks VALUES (?, ?, ?)", (c["id"], c["text"], c["source"]))
        conn.execute("INSERT INTO chunks_fts(rowid, text) VALUES (?, ?)", (c["id"], c["text"]))
    conn.commit()
    return conn


def search_bm25(conn: sqlite3.Connection, query: str, top_k: int = 20) -> list[int]:
    """BM25 search via FTS5. Returns chunk IDs ordered by relevance."""
    # Escape special FTS5 characters
    safe_query = re.sub(r'[^\w\s]', ' ', query)
    try:
        rows = conn.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?",
            (safe_query, top_k)
        ).fetchall()
        return [r[0] for r in rows]
    except sqlite3.OperationalError:
        return []


# ─── Dense Search ────────────────────────────────────────────────────────────

def search_dense(query_emb: np.ndarray, all_embs: np.ndarray, top_k: int = 20) -> list[int]:
    """Brute-force cosine similarity. all_embs should be L2-normalized."""
    scores = all_embs @ query_emb
    top_indices = np.argsort(scores)[::-1][:top_k]
    return top_indices.tolist()


# ─── RRF Fusion ──────────────────────────────────────────────────────────────

def rrf_fusion(results_lists: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion."""
    scores: dict[int, float] = {}
    for results in results_lists:
        for rank, doc_id in enumerate(results):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return [doc_id for doc_id, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


# ─── Evaluation ──────────────────────────────────────────────────────────────

def recall_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    """Recall@k: fraction of relevant docs found in top-k results."""
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def mrr(retrieved: list[int], relevant: set[int]) -> float:
    """Mean Reciprocal Rank."""
    for rank, doc_id in enumerate(retrieved):
        if doc_id in relevant:
            return 1.0 / (rank + 1)
    return 0.0


# ─── Evaluation Query Builder ────────────────────────────────────────────────

def build_eval_queries(chunks: list[dict]) -> list[dict]:
    """
    Build evaluation queries from the corpus.

    Strategy: For each chunk, take a key sentence and form a question.
    The chunk itself is the "relevant" result.
    This is a proxy evaluation — for real eval, manually label queries.
    """
    eval_queries = []
    # Sample every 10th chunk to avoid redundancy
    for chunk in chunks[::10]:
        sentences = re.split(r'(?<=[.!?])\s+', chunk["text"])
        if not sentences or len(sentences[0]) < 20:
            continue

        # Use first sentence as a pseudo-query (keyword overlap guarantees partial relevance)
        key_sentence = sentences[0][:100]
        eval_queries.append({
            "query": key_sentence,
            "relevant_chunk_ids": {chunk["id"]},
            "source": chunk["source"],
        })

    # Limit to 30 queries
    return eval_queries[:30]


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Experiment 2: Embedding + Retrieval")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--corpus-dir", type=Path, default=CORPUS_DIR)
    args = parser.parse_args()

    print("=" * 70)
    print("EXPERIMENT 2: EMBEDDING + RETRIEVAL")
    print("=" * 70)

    # 1. Parse corpus
    print("\n[1/5] Parsing corpus...")
    if not args.corpus_dir.exists() or not any(args.corpus_dir.iterdir()):
        print(f"\nERROR: No documents found in {args.corpus_dir}")
        print("Place PDF or DOCX files in data/corpus/ and re-run.")
        return

    with timer("parse_corpus") as t_parse:
        chunks = parse_and_chunk_corpus(args.corpus_dir)

    if not chunks:
        print("ERROR: No chunks extracted. Check your documents.")
        return

    # 2. Embed
    print(f"\n[2/5] Benchmarking embeddings ({args.embedding_model})...")
    embeddings, embed_model, embed_stats = benchmark_embedding(chunks, args.embedding_model)

    print(f"  {embed_stats['chunks_per_sec']:.0f} chunks/sec")
    print(f"  {embed_stats['ms_per_chunk']:.1f} ms/chunk")
    print(f"  Query embed: {embed_stats['query_embed_avg_ms']:.1f} ms avg")
    print(f"  Model RAM: {embed_stats['model_ram_mb']:.0f} MB")

    # Normalize embeddings for cosine similarity
    emb_matrix = np.stack(embeddings).astype(np.float32)
    norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
    emb_matrix = emb_matrix / (norms + 1e-10)

    # 3. Build BM25 index
    print("\n[3/5] Building BM25 index...")
    db_path = str(DATA_DIR / "exp02_test.db")
    with timer("build_bm25") as t_bm25:
        conn = build_bm25_index(db_path, chunks)
    print(f"  Built in {t_bm25.duration_ms:.0f}ms")

    # 4. Build evaluation queries
    print("\n[4/5] Building evaluation queries...")
    eval_queries = build_eval_queries(chunks)
    print(f"  {len(eval_queries)} evaluation queries")

    # 5. Run retrieval benchmarks
    print("\n[5/5] Running retrieval benchmarks...")

    retrieval_results = []
    bm25_times, dense_times, hybrid_times = [], [], []
    bm25_recalls, dense_recalls, hybrid_recalls = [], [], []
    bm25_mrrs, dense_mrrs, hybrid_mrrs = [], [], []

    for eq in eval_queries:
        query = eq["query"]
        relevant = eq["relevant_chunk_ids"]

        # Embed query
        query_emb = list(embed_model.embed([query]))[0]
        query_emb = query_emb / (np.linalg.norm(query_emb) + 1e-10)

        # BM25
        with timer("bm25") as t_b:
            bm25_results = search_bm25(conn, query, top_k=20)
        bm25_times.append(t_b.duration_ms)

        # Dense
        with timer("dense") as t_d:
            dense_results = search_dense(query_emb, emb_matrix, top_k=20)
        dense_times.append(t_d.duration_ms)

        # Hybrid RRF
        with timer("hybrid") as t_h:
            hybrid_results = rrf_fusion([bm25_results, dense_results])[:20]
        hybrid_times.append(t_h.duration_ms)

        # Evaluate
        for strategy, results, times_list, recalls_list, mrrs_list in [
            ("bm25", bm25_results, bm25_times, bm25_recalls, bm25_mrrs),
            ("dense", dense_results, dense_times, dense_recalls, dense_mrrs),
            ("hybrid", hybrid_results, hybrid_times, hybrid_recalls, hybrid_mrrs),
        ]:
            recalls_list.append(recall_at_k(results, relevant, 10))
            mrrs_list.append(mrr(results, relevant))

        retrieval_results.append({
            "query": query[:80],
            "bm25_recall_10": recall_at_k(bm25_results, relevant, 10),
            "dense_recall_10": recall_at_k(dense_results, relevant, 10),
            "hybrid_recall_10": recall_at_k(hybrid_results, relevant, 10),
            "bm25_ms": round(t_b.duration_ms, 2),
            "dense_ms": round(t_d.duration_ms, 2),
            "hybrid_ms": round(t_h.duration_ms, 2),
        })

    # ─── Summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("RESULTS")
    print(f"{'='*70}")

    summary = {
        "bm25": {
            "avg_recall_10": round(sum(bm25_recalls) / len(bm25_recalls), 3),
            "avg_mrr": round(sum(bm25_mrrs) / len(bm25_mrrs), 3),
            "avg_latency_ms": round(sum(bm25_times) / len(bm25_times), 2),
        },
        "dense": {
            "avg_recall_10": round(sum(dense_recalls) / len(dense_recalls), 3),
            "avg_mrr": round(sum(dense_mrrs) / len(dense_mrrs), 3),
            "avg_latency_ms": round(sum(dense_times) / len(dense_times), 2),
        },
        "hybrid": {
            "avg_recall_10": round(sum(hybrid_recalls) / len(hybrid_recalls), 3),
            "avg_mrr": round(sum(hybrid_mrrs) / len(hybrid_mrrs), 3),
            "avg_latency_ms": round(sum(hybrid_times) / len(hybrid_times), 2),
        },
    }

    headers = ["Strategy", "Recall@10", "MRR", "Avg Latency (ms)"]
    rows = [
        ["BM25", summary["bm25"]["avg_recall_10"], summary["bm25"]["avg_mrr"], summary["bm25"]["avg_latency_ms"]],
        ["Dense", summary["dense"]["avg_recall_10"], summary["dense"]["avg_mrr"], summary["dense"]["avg_latency_ms"]],
        ["Hybrid RRF", summary["hybrid"]["avg_recall_10"], summary["hybrid"]["avg_mrr"], summary["hybrid"]["avg_latency_ms"]],
    ]
    print_table(headers, rows, "Retrieval Strategy Comparison")

    # Pass/fail checks
    print(f"\nPASS CRITERIA:")
    print(f"  [{'PASS' if embed_stats['chunks_per_sec'] >= 50 else 'FAIL'}] Embedding >= 50 chunks/sec "
          f"(actual: {embed_stats['chunks_per_sec']:.0f})")
    print(f"  [{'PASS' if embed_stats['query_embed_avg_ms'] < 50 else 'FAIL'}] Query embed < 50ms "
          f"(actual: {embed_stats['query_embed_avg_ms']:.1f}ms)")
    print(f"  [{'PASS' if summary['bm25']['avg_latency_ms'] < 20 else 'FAIL'}] BM25 < 20ms "
          f"(actual: {summary['bm25']['avg_latency_ms']:.1f}ms)")
    print(f"  [{'PASS' if summary['dense']['avg_latency_ms'] < 100 else 'FAIL'}] Dense < 100ms "
          f"(actual: {summary['dense']['avg_latency_ms']:.1f}ms)")
    print(f"  [{'PASS' if summary['hybrid']['avg_recall_10'] >= 0.70 else 'FAIL'}] Hybrid Recall@10 >= 0.70 "
          f"(actual: {summary['hybrid']['avg_recall_10']:.3f})")

    # Save
    conn.close()
    save_results("exp02_embedding_retrieval", {
        "experiment": "exp02_embedding_retrieval",
        "corpus_stats": {
            "num_chunks": len(chunks),
            "num_files": len(set(c["source"] for c in chunks)),
            "parse_time_ms": round(t_parse.duration_ms, 1),
        },
        "embedding_stats": embed_stats,
        "retrieval_summary": summary,
        "retrieval_details": retrieval_results,
    })


if __name__ == "__main__":
    main()
