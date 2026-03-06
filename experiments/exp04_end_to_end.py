"""
Experiment 4: End-to-End Latency Breakdown
===========================================
Wires the complete pipeline and measures per-component latency.
Tests with different context token counts (100, 200, 300, 500).

Requires: Exp 1 (model selection), Exp 2 (index built)

Usage:
  python -m experiments.exp04_end_to_end --model models/qwen3-1.7b-q4_k_m.gguf
  python -m experiments.exp04_end_to_end --model models/pleias-rag-1b-q4_k_m.gguf
"""

import argparse
import sqlite3
import re
import gc
from pathlib import Path

import numpy as np

from experiments.common import (
    DATA_DIR,
    MODELS_DIR,
    BENCHMARK_CONTEXT,
    get_memory_usage_mb,
    load_sample_questions,
    print_table,
    save_results,
    timer,
)

CONTEXT_TOKEN_TARGETS = [100, 200, 300, 500]
CHARS_PER_TOKEN = 4  # rough estimate for English text

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question based ONLY on the provided context. "
    "Be concise — 1-2 sentences. "
    "If the context doesn't contain the answer, say \"I don't have enough information.\""
)


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate text to approximately max_tokens (rough char-based estimate)."""
    max_chars = max_tokens * CHARS_PER_TOKEN
    if len(text) <= max_chars:
        return text
    # Try to break at sentence boundary
    truncated = text[:max_chars]
    last_period = truncated.rfind('.')
    if last_period > max_chars * 0.7:
        return truncated[:last_period + 1]
    return truncated


def build_messages(context: str, question: str) -> list[dict]:
    """Build chat messages for create_chat_completion(). Works with any model template."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]


def main():
    parser = argparse.ArgumentParser(description="Experiment 4: End-to-End Latency")
    parser.add_argument("--model", type=Path, required=True,
                        help="Path to GGUF model file")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-gen-tokens", type=int, default=60)
    parser.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5")
    args = parser.parse_args()

    print("=" * 70)
    print("EXPERIMENT 4: END-TO-END LATENCY BREAKDOWN")
    print("=" * 70)

    if not args.model.exists():
        print(f"ERROR: Model not found: {args.model}")
        return

    db_path = str(DATA_DIR / "exp02_test.db")
    if not Path(db_path).exists():
        print(f"ERROR: Run experiment 2 first. Database not found: {db_path}")
        return

    print(f"\n  Model: {args.model.name}")
    print(f"  Threads: {args.threads}")

    # ─── Load Components ─────────────────────────────────────────────────
    print("\n[1/3] Loading components...")

    from llama_cpp import Llama
    from fastembed import TextEmbedding
    from flashrank import Ranker, RerankRequest

    mem_start = get_memory_usage_mb()

    with timer("load_embedder") as t_emb:
        embedder = TextEmbedding(args.embedding_model)
    print(f"  Embedder: {t_emb.duration_ms:.0f}ms")

    with timer("load_ranker") as t_rank:
        ranker = Ranker(model_name="ms-marco-TinyBERT-L-2-v2")
    print(f"  Ranker: {t_rank.duration_ms:.0f}ms")

    with timer("load_llm") as t_llm:
        llm = Llama(
            model_path=str(args.model),
            n_ctx=2048,
            n_gpu_layers=0,  # CPU-only — target hardware has no GPU
            n_threads=args.threads,
            n_threads_batch=args.threads,
            flash_attn=True,
            verbose=False,
        )
    print(f"  LLM: {t_llm.duration_ms:.0f}ms")

    mem_loaded = get_memory_usage_mb()
    print(f"  Total RAM after loading: {mem_loaded:.0f} MB (+{mem_loaded - mem_start:.0f} MB)")

    # Load chunks + embeddings from DB
    conn = sqlite3.connect(db_path)
    chunks_data = conn.execute("SELECT id, text, source FROM chunks").fetchall()
    chunk_lookup = {r[0]: r[1] for r in chunks_data}
    chunk_texts = [r[1] for r in chunks_data]
    chunk_ids = [r[0] for r in chunks_data]

    # Re-embed for dense search (or load from cache if available)
    print("\n  Embedding corpus for dense search...")
    with timer("embed_corpus") as t_ec:
        all_embeddings = np.array(list(embedder.embed(chunk_texts)), dtype=np.float32)
    norms = np.linalg.norm(all_embeddings, axis=1, keepdims=True)
    all_embeddings = all_embeddings / (norms + 1e-10)
    print(f"  {len(chunk_texts)} chunks embedded in {t_ec.duration_ms:.0f}ms")

    # ─── Run Pipeline ────────────────────────────────────────────────────
    print("\n[2/3] Running end-to-end pipeline...")

    questions = load_sample_questions()[:10]  # Use first 10 for speed
    all_results = []

    for ctx_target in CONTEXT_TOKEN_TARGETS:
        print(f"\n  --- Context target: {ctx_target} tokens ---")

        for qi, qdata in enumerate(questions):
            question = qdata["question"]
            timings = {"context_tokens_target": ctx_target}

            # Step 1: Embed query
            with timer("embed_query") as t1:
                query_emb = list(embedder.embed([question]))[0]
                query_emb = query_emb / (np.linalg.norm(query_emb) + 1e-10)
            timings["embed_query_ms"] = round(t1.duration_ms, 2)

            # Step 2: BM25 search
            safe_q = re.sub(r'[^\w\s]', ' ', question)
            with timer("bm25") as t2:
                try:
                    bm25_rows = conn.execute(
                        "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT 100",
                        (safe_q,)
                    ).fetchall()
                    bm25_ids = [r[0] for r in bm25_rows]
                except sqlite3.OperationalError:
                    bm25_ids = []
            timings["bm25_ms"] = round(t2.duration_ms, 2)

            # Step 3: Dense search
            with timer("dense") as t3:
                scores = all_embeddings @ query_emb
                dense_idx = np.argsort(scores)[::-1][:100]
                dense_ids = [chunk_ids[i] for i in dense_idx]
            timings["dense_ms"] = round(t3.duration_ms, 2)

            # Step 4: RRF fusion
            with timer("rrf") as t4:
                fused_scores: dict[int, float] = {}
                for results in [bm25_ids, dense_ids]:
                    for rank, doc_id in enumerate(results):
                        fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (60 + rank + 1)
                fused_ids = [did for did, _ in sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)][:20]
            timings["rrf_ms"] = round(t4.duration_ms, 2)

            # Step 5: Rerank
            passages = [{"id": did, "text": chunk_lookup[did]} for did in fused_ids if did in chunk_lookup]
            with timer("rerank") as t5:
                if passages:
                    reranked = ranker.rerank(RerankRequest(query=question, passages=passages))
                    top_ids = [r["id"] for r in reranked[:3]]
                else:
                    top_ids = fused_ids[:3]
            timings["rerank_ms"] = round(t5.duration_ms, 2)

            # Step 6: Build context (truncated to target token count)
            with timer("build_context") as t6:
                context_parts = [chunk_lookup[did] for did in top_ids if did in chunk_lookup]
                full_context = "\n\n".join(context_parts)
                context = truncate_to_tokens(full_context, ctx_target)
            timings["build_context_ms"] = round(t6.duration_ms, 2)
            timings["context_chars"] = len(context)
            timings["context_tokens_approx"] = len(context) // CHARS_PER_TOKEN

            # Step 7: LLM generate
            messages = build_messages(context, question)
            with timer("llm_generate") as t7:
                output = llm.create_chat_completion(
                    messages=messages,
                    max_tokens=args.max_gen_tokens,
                    temperature=0.1,
                    top_p=0.9,
                )
            timings["llm_generate_ms"] = round(t7.duration_ms, 2)

            usage = output.get("usage", {})
            timings["prompt_tokens"] = usage.get("prompt_tokens", 0)
            timings["completion_tokens"] = usage.get("completion_tokens", 0)
            timings["answer"] = output["choices"][0]["message"]["content"].strip()

            # Totals
            retrieval_ms = t1.duration_ms + t2.duration_ms + t3.duration_ms + t4.duration_ms + t5.duration_ms
            total_ms = retrieval_ms + t6.duration_ms + t7.duration_ms

            timings["retrieval_total_ms"] = round(retrieval_ms, 2)
            timings["total_ms"] = round(total_ms, 2)
            timings["question"] = question
            timings["question_type"] = qdata["type"]

            all_results.append(timings)

            status = "OK" if total_ms < 3000 else "OVER"
            print(f"    Q{qi+1:02d} | {total_ms:7.0f}ms total | "
                  f"retr={retrieval_ms:.0f}ms llm={t7.duration_ms:.0f}ms | "
                  f"{timings['completion_tokens']} tok | [{status}]")

    conn.close()

    # ─── Summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("SUMMARY BY CONTEXT SIZE")
    print(f"{'='*70}")

    headers = ["Ctx Tokens", "Avg Total ms", "Avg Retrieval ms", "Avg LLM ms", "Under 3s", "Avg Gen Tok"]
    rows = []

    for ctx_target in CONTEXT_TOKEN_TARGETS:
        subset = [r for r in all_results if r["context_tokens_target"] == ctx_target]
        if not subset:
            continue
        avg_total = sum(r["total_ms"] for r in subset) / len(subset)
        avg_retr = sum(r["retrieval_total_ms"] for r in subset) / len(subset)
        avg_llm = sum(r["llm_generate_ms"] for r in subset) / len(subset)
        under_3s = sum(1 for r in subset if r["total_ms"] < 3000)
        avg_gen = sum(r["completion_tokens"] for r in subset) / len(subset)

        rows.append([
            ctx_target,
            f"{avg_total:.0f}",
            f"{avg_retr:.0f}",
            f"{avg_llm:.0f}",
            f"{under_3s}/{len(subset)}",
            f"{avg_gen:.0f}",
        ])

    print_table(headers, rows, "Latency by Context Size")

    # Overall pass/fail
    best_ctx = min(CONTEXT_TOKEN_TARGETS, key=lambda ct: sum(
        r["total_ms"] for r in all_results if r["context_tokens_target"] == ct
    ) / max(1, len([r for r in all_results if r["context_tokens_target"] == ct])))

    best_subset = [r for r in all_results if r["context_tokens_target"] == best_ctx]
    avg_best = sum(r["total_ms"] for r in best_subset) / len(best_subset) if best_subset else 9999
    avg_retr_best = sum(r["retrieval_total_ms"] for r in best_subset) / len(best_subset) if best_subset else 9999

    print(f"\n  Best context size: {best_ctx} tokens (avg {avg_best:.0f}ms)")
    print(f"\nPASS CRITERIA:")
    print(f"  [{'PASS' if avg_best < 3000 else 'FAIL'}] Total < 3000ms "
          f"(actual: {avg_best:.0f}ms @ {best_ctx} tokens)")
    print(f"  [{'PASS' if avg_retr_best < 500 else 'FAIL'}] Retrieval < 500ms "
          f"(actual: {avg_retr_best:.0f}ms)")
    print(f"  Peak RAM: {get_memory_usage_mb():.0f} MB")

    save_results("exp04_end_to_end", {
        "experiment": "exp04_end_to_end",
        "model": str(args.model),
        "threads": args.threads,
        "best_context_tokens": best_ctx,
        "best_avg_total_ms": round(avg_best, 1),
        "peak_ram_mb": round(get_memory_usage_mb(), 0),
        "results": all_results,
    })


if __name__ == "__main__":
    main()
