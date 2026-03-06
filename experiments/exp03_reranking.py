"""
Experiment 3: Reranking with FlashRank
=======================================
Measures FlashRank latency and its impact on retrieval precision.
Uses results from Experiment 2's index or builds a fresh one.

Usage:
  python -m experiments.exp03_reranking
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

FLASHRANK_MODEL = "ms-marco-TinyBERT-L-2-v2"


def load_chunks_from_db(db_path: str) -> list[dict]:
    """Load chunks from experiment 2's database."""
    conn = sqlite3.connect(db_path)
    rows = conn.execute("SELECT id, text, source FROM chunks").fetchall()
    conn.close()
    return [{"id": r[0], "text": r[1], "source": r[2]} for r in rows]


def get_test_queries(chunks: list[dict]) -> list[dict]:
    """Build test queries with known relevant chunks."""
    queries = []
    for chunk in chunks[::10][:20]:
        sentences = re.split(r'(?<=[.!?])\s+', chunk["text"])
        if sentences and len(sentences[0]) >= 20:
            queries.append({
                "query": sentences[0][:100],
                "relevant_ids": {chunk["id"]},
            })
    return queries


def search_bm25(db_path: str, query: str, top_k: int = 20) -> list[int]:
    """Quick BM25 search for test data."""
    conn = sqlite3.connect(db_path)
    safe_query = re.sub(r'[^\w\s]', ' ', query)
    try:
        rows = conn.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?",
            (safe_query, top_k)
        ).fetchall()
        conn.close()
        return [r[0] for r in rows]
    except sqlite3.OperationalError:
        conn.close()
        return []


def precision_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    """Precision@k."""
    if k == 0:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / k


def recall_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def main():
    parser = argparse.ArgumentParser(description="Experiment 3: Reranking")
    parser.add_argument("--model", default=FLASHRANK_MODEL)
    args = parser.parse_args()

    print("=" * 70)
    print("EXPERIMENT 3: RERANKING WITH FLASHRANK")
    print("=" * 70)

    # Load chunks
    db_path = str(DATA_DIR / "exp02_test.db")
    if Path(db_path).exists():
        print("\n  Loading chunks from exp02 database...")
        chunks = load_chunks_from_db(db_path)
    else:
        print("\n  ERROR: Run experiment 2 first to build the index.")
        print(f"  Expected database at: {db_path}")
        return

    chunk_lookup = {c["id"]: c["text"] for c in chunks}
    print(f"  {len(chunks)} chunks loaded")

    # Load FlashRank
    print(f"\n  Loading FlashRank ({args.model})...")
    mem_before = get_memory_usage_mb()

    from flashrank import Ranker, RerankRequest

    with timer("flashrank_load") as t_load:
        ranker = Ranker(model_name=args.model)
    mem_after = get_memory_usage_mb()

    print(f"  Loaded in {t_load.duration_ms:.0f}ms")
    print(f"  RAM usage: {mem_after - mem_before:.1f} MB")

    # Build test queries
    queries = get_test_queries(chunks)
    print(f"\n  {len(queries)} test queries")

    # Run reranking experiments
    results = []
    rerank_times = []
    precision_before_list = []
    precision_after_list = []
    recall_before_list = []
    recall_after_list = []

    for qi, qdata in enumerate(queries):
        query = qdata["query"]
        relevant = qdata["relevant_ids"]

        # Get BM25 results as baseline ordering
        bm25_ids = search_bm25(db_path, query, top_k=20)
        if not bm25_ids:
            continue

        # Build passages for FlashRank
        passages = []
        for doc_id in bm25_ids:
            if doc_id in chunk_lookup:
                passages.append({"id": doc_id, "text": chunk_lookup[doc_id]})

        if not passages:
            continue

        # Rerank
        rerank_request = RerankRequest(query=query, passages=passages)
        with timer(f"rerank_q{qi}") as t_rerank:
            reranked = ranker.rerank(rerank_request)
        rerank_times.append(t_rerank.duration_ms)

        # Extract reranked IDs and scores
        reranked_ids = [r["id"] for r in reranked]
        reranked_scores = [r["score"] for r in reranked]

        # Evaluate before/after
        p_before_3 = precision_at_k(bm25_ids, relevant, 3)
        p_after_3 = precision_at_k(reranked_ids, relevant, 3)
        r_before_5 = recall_at_k(bm25_ids, relevant, 5)
        r_after_5 = recall_at_k(reranked_ids, relevant, 5)

        precision_before_list.append(p_before_3)
        precision_after_list.append(p_after_3)
        recall_before_list.append(r_before_5)
        recall_after_list.append(r_after_5)

        results.append({
            "query": query[:80],
            "num_candidates": len(passages),
            "rerank_ms": round(t_rerank.duration_ms, 2),
            "precision_at_3_before": p_before_3,
            "precision_at_3_after": p_after_3,
            "recall_at_5_before": r_before_5,
            "recall_at_5_after": r_after_5,
            "top_3_scores": [round(s, 4) for s in reranked_scores[:3]],
            "score_range": [round(min(reranked_scores), 4), round(max(reranked_scores), 4)],
        })

    # ─── Summary ─────────────────────────────────────────────────────────
    if not results:
        print("\nERROR: No queries produced results. Check the BM25 index.")
        return

    avg_rerank_ms = sum(rerank_times) / len(rerank_times)
    avg_p_before = sum(precision_before_list) / len(precision_before_list)
    avg_p_after = sum(precision_after_list) / len(precision_after_list)
    p_improvement = ((avg_p_after - avg_p_before) / avg_p_before * 100) if avg_p_before > 0 else 0

    print(f"\n{'='*70}")
    print("RESULTS")
    print(f"{'='*70}")

    headers = ["Metric", "Value"]
    rows = [
        ["FlashRank model", args.model],
        ["FlashRank RAM", f"{mem_after - mem_before:.1f} MB"],
        ["Load time", f"{t_load.duration_ms:.0f} ms"],
        ["Avg rerank time (20 candidates)", f"{avg_rerank_ms:.1f} ms"],
        ["Min rerank time", f"{min(rerank_times):.1f} ms"],
        ["Max rerank time", f"{max(rerank_times):.1f} ms"],
        ["", ""],
        ["Precision@3 before reranking", f"{avg_p_before:.3f}"],
        ["Precision@3 after reranking", f"{avg_p_after:.3f}"],
        ["Precision improvement", f"{p_improvement:+.1f}%"],
        ["", ""],
        ["Recall@5 before", f"{sum(recall_before_list)/len(recall_before_list):.3f}"],
        ["Recall@5 after", f"{sum(recall_after_list)/len(recall_after_list):.3f}"],
    ]
    print_table(headers, rows, "FlashRank Reranking Impact")

    # Pass/fail
    print(f"\nPASS CRITERIA:")
    print(f"  [{'PASS' if avg_rerank_ms < 200 else 'FAIL'}] Rerank < 200ms "
          f"(actual: {avg_rerank_ms:.1f}ms)")
    print(f"  [{'PASS' if (mem_after - mem_before) < 50 else 'FAIL'}] RAM < 50MB "
          f"(actual: {mem_after - mem_before:.1f}MB)")
    print(f"  [{'PASS' if p_improvement >= 15 else 'WARN'}] Precision improvement >= 15% "
          f"(actual: {p_improvement:+.1f}%)")

    save_results("exp03_reranking", {
        "experiment": "exp03_reranking",
        "flashrank_model": args.model,
        "flashrank_load_ms": round(t_load.duration_ms, 1),
        "flashrank_ram_mb": round(mem_after - mem_before, 1),
        "avg_rerank_ms": round(avg_rerank_ms, 2),
        "precision_improvement_pct": round(p_improvement, 1),
        "avg_precision_at_3_before": round(avg_p_before, 3),
        "avg_precision_at_3_after": round(avg_p_after, 3),
        "results": results,
    })


if __name__ == "__main__":
    main()
