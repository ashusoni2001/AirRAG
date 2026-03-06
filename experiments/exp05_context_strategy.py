"""
Experiment 5: Context Strategy Comparison
==========================================
Compares how different ways of building context affect LLM latency and answer quality.

Strategies:
  1. full_chunks    — Top-3 chunks concatenated verbatim
  2. focused_sents  — FlashRank re-scores individual sentences, take top-6
  3. key_sents      — Keyword overlap heuristic, take top-4

Requires: Exp 1 (model), Exp 2 (index)

Usage:
  python -m experiments.exp05_context_strategy --model models/qwen3-1.7b-q4_k_m.gguf
"""

import argparse
import sqlite3
import re
import string
from pathlib import Path

import numpy as np

from experiments.common import (
    DATA_DIR,
    BENCHMARK_CONTEXT,
    get_memory_usage_mb,
    load_sample_questions,
    print_table,
    save_results,
    timer,
)


CHARS_PER_TOKEN = 4


# ─── Context Strategies ─────────────────────────────────────────────────────

def strategy_full_chunks(chunks: list[str], query: str, **kwargs) -> str:
    """Concatenate top chunks verbatim. Simplest approach."""
    return "\n\n".join(chunks)


def strategy_focused_sentences(chunks: list[str], query: str, ranker=None, max_sentences: int = 6, **kwargs) -> str:
    """Extract most relevant sentences using FlashRank reranking."""
    from flashrank import RerankRequest

    # Split all chunks into sentences
    all_sentences = []
    for chunk in chunks:
        sents = re.split(r'(?<=[.!?])\s+', chunk.strip())
        all_sentences.extend(s.strip() for s in sents if len(s.strip()) > 15)

    if not all_sentences:
        return "\n\n".join(chunks)

    # Rerank sentences against the query
    passages = [{"id": i, "text": s} for i, s in enumerate(all_sentences)]
    reranked = ranker.rerank(RerankRequest(query=query, passages=passages))

    # Take top-k sentences
    top_indices = [r["id"] for r in reranked[:max_sentences]]
    # Preserve original order for readability
    top_indices_sorted = sorted(top_indices)
    selected = [all_sentences[i] for i in top_indices_sorted]
    return " ".join(selected)


def strategy_key_sentences(chunks: list[str], query: str, max_sentences: int = 4, **kwargs) -> str:
    """Select sentences with highest keyword overlap with the query. No model needed."""
    query_words = set(query.lower().translate(str.maketrans('', '', string.punctuation)).split())

    scored = []
    for chunk in chunks:
        sents = re.split(r'(?<=[.!?])\s+', chunk.strip())
        for s in sents:
            if len(s.strip()) < 15:
                continue
            s_words = set(s.lower().translate(str.maketrans('', '', string.punctuation)).split())
            overlap = len(query_words & s_words)
            scored.append((overlap, s.strip()))

    scored.sort(reverse=True)
    selected = [s for _, s in scored[:max_sentences]]
    return " ".join(selected)


# ─── Chat Messages Builder ───────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question based ONLY on the provided context. "
    "Be concise — 1-2 sentences. "
    "If the context doesn't contain the answer, say \"I don't have enough information.\""
)


def build_messages(context: str, question: str) -> list[dict]:
    """Build chat messages for create_chat_completion(). Works with any model template."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Experiment 5: Context Strategy")
    parser.add_argument("--model", type=Path, required=True, help="GGUF model path")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=60)
    args = parser.parse_args()

    print("=" * 70)
    print("EXPERIMENT 5: CONTEXT STRATEGY COMPARISON")
    print("=" * 70)

    if not args.model.exists():
        print(f"ERROR: Model not found: {args.model}")
        return

    db_path = str(DATA_DIR / "exp02_test.db")
    if not Path(db_path).exists():
        print("ERROR: Run experiment 2 first.")
        return

    # Load components
    print("\n  Loading components...")

    from llama_cpp import Llama
    from fastembed import TextEmbedding
    from flashrank import Ranker, RerankRequest

    embedder = TextEmbedding("BAAI/bge-small-en-v1.5")
    ranker = Ranker(model_name="ms-marco-TinyBERT-L-2-v2")
    llm = Llama(
        model_path=str(args.model),
        n_ctx=2048,
        n_gpu_layers=0,  # CPU-only — target hardware has no GPU
        n_threads=args.threads,
        n_threads_batch=args.threads,
        flash_attn=True,
        verbose=False,
    )

    # Load chunks
    conn = sqlite3.connect(db_path)
    chunk_rows = conn.execute("SELECT id, text FROM chunks").fetchall()
    chunk_lookup = {r[0]: r[1] for r in chunk_rows}
    chunk_texts = [r[1] for r in chunk_rows]
    chunk_ids = [r[0] for r in chunk_rows]

    # Embed corpus
    print("  Embedding corpus...")
    all_embs = np.array(list(embedder.embed(chunk_texts)), dtype=np.float32)
    norms = np.linalg.norm(all_embs, axis=1, keepdims=True)
    all_embs = all_embs / (norms + 1e-10)

    # Define strategies
    strategies = {
        "full_chunks": {"fn": strategy_full_chunks, "kwargs": {}},
        "focused_sentences": {"fn": strategy_focused_sentences, "kwargs": {"ranker": ranker, "max_sentences": 6}},
        "key_sentences": {"fn": strategy_key_sentences, "kwargs": {"max_sentences": 4}},
    }

    # Run experiment
    print("\n  Running strategies...")
    questions = load_sample_questions()[:10]
    results = []

    for qi, qdata in enumerate(questions):
        question = qdata["question"]

        # Retrieve top-3 chunks
        q_emb = list(embedder.embed([question]))[0]
        q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-10)
        scores = all_embs @ q_emb
        top_idx = np.argsort(scores)[::-1][:3]
        top_chunks = [chunk_texts[i] for i in top_idx]

        for strat_name, strat_info in strategies.items():
            # Build context
            with timer(f"ctx_{strat_name}") as t_ctx:
                context = strat_info["fn"](top_chunks, question, **strat_info["kwargs"])
            ctx_tokens_approx = len(context) // CHARS_PER_TOKEN

            # Generate
            messages = build_messages(context, question)
            with timer(f"llm_{strat_name}") as t_llm:
                output = llm.create_chat_completion(
                    messages=messages,
                    max_tokens=args.max_tokens,
                    temperature=0.1,
                    top_p=0.9,
                )

            answer = output["choices"][0]["message"]["content"].strip()
            usage = output.get("usage", {})

            total_ms = t_ctx.duration_ms + t_llm.duration_ms

            results.append({
                "question": question,
                "question_type": qdata["type"],
                "strategy": strat_name,
                "context_chars": len(context),
                "context_tokens_approx": ctx_tokens_approx,
                "context_build_ms": round(t_ctx.duration_ms, 2),
                "llm_ms": round(t_llm.duration_ms, 2),
                "total_ms": round(total_ms, 2),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "answer": answer,
                "expected": qdata["expected_answer"],
            })

            print(f"    Q{qi+1:02d} [{strat_name:20s}] "
                  f"{ctx_tokens_approx:4d} tok | ctx={t_ctx.duration_ms:5.0f}ms | "
                  f"llm={t_llm.duration_ms:6.0f}ms | total={total_ms:6.0f}ms")

    conn.close()

    # ─── Summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("SUMMARY BY STRATEGY")
    print(f"{'='*70}")

    headers = ["Strategy", "Avg Ctx Tokens", "Avg Ctx ms", "Avg LLM ms", "Avg Total ms", "Token Reduction"]
    rows = []

    full_chunks_avg_tokens = 0
    for strat_name in strategies:
        subset = [r for r in results if r["strategy"] == strat_name]
        avg_tokens = sum(r["context_tokens_approx"] for r in subset) / len(subset)
        avg_ctx_ms = sum(r["context_build_ms"] for r in subset) / len(subset)
        avg_llm_ms = sum(r["llm_ms"] for r in subset) / len(subset)
        avg_total = sum(r["total_ms"] for r in subset) / len(subset)

        if strat_name == "full_chunks":
            full_chunks_avg_tokens = avg_tokens

        reduction = ((1 - avg_tokens / full_chunks_avg_tokens) * 100) if full_chunks_avg_tokens > 0 else 0

        rows.append([
            strat_name,
            f"{avg_tokens:.0f}",
            f"{avg_ctx_ms:.1f}",
            f"{avg_llm_ms:.0f}",
            f"{avg_total:.0f}",
            f"{reduction:.0f}%" if strat_name != "full_chunks" else "baseline",
        ])

    print_table(headers, rows, "Strategy Comparison")

    # Quality comparison (print answers side by side for manual review)
    print(f"\n{'='*70}")
    print("ANSWER COMPARISON (first 5 questions — review manually)")
    print(f"{'='*70}")

    for qi in range(min(5, len(questions))):
        q = questions[qi]
        print(f"\n  Q{qi+1}: {q['question']}")
        print(f"  Expected: {q['expected_answer']}")
        for strat_name in strategies:
            match = [r for r in results if r["question"] == q["question"] and r["strategy"] == strat_name]
            if match:
                print(f"  [{strat_name:20s}]: {match[0]['answer'][:100]}")

    save_results("exp05_context_strategy", {
        "experiment": "exp05_context_strategy",
        "model": str(args.model),
        "strategies": list(strategies.keys()),
        "results": results,
    })


if __name__ == "__main__":
    main()
