"""Evaluate all 20 QnA questions against the pipeline and print results.

Usage:
    python scripts/eval_qna.py                     # GPU mode (dev)
    python scripts/eval_qna.py --cpu               # CPU-only mode (target hardware sim)
    python scripts/eval_qna.py --cpu --no-expand   # CPU, no query expansion
    python scripts/eval_qna.py --expand-mode llm   # Force LLM-based expansion
    python scripts/eval_qna.py --expand-mode keyword  # Force keyword expansion
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description="OpenRAG QnA Evaluation")
    parser.add_argument("--cpu", action="store_true", help="CPU-only mode (no GPU layers)")
    parser.add_argument("--no-expand", action="store_true", help="Disable query expansion")
    parser.add_argument("--expand-mode", choices=["keyword", "llm"], default=None,
                        help="Override query expansion mode")
    parser.add_argument("--model", type=str, default=None, help="Override model path")
    parser.add_argument("--db", type=str, default=None, help="Override database path")
    args = parser.parse_args()

    from openrag.config import OpenRAGConfig
    from openrag.pipeline import Pipeline

    # Load QnA
    qna_path = ROOT / "Testing-Data" / "QnA.txt"
    qna_data = json.loads(qna_path.read_text(encoding="utf-8"))
    questions = qna_data["questions"]

    # Setup config
    config = OpenRAGConfig.from_toml(str(ROOT / "openrag.toml"))
    config.db_path = args.db or str(ROOT / "data" / "ui.db")

    if args.model:
        config.llm.model_path = str(ROOT / "models" / args.model)
    elif not Path(config.llm.model_path).is_absolute():
        config.llm.model_path = str(ROOT / config.llm.model_path)

    # CPU vs GPU
    if args.cpu:
        config.llm.n_gpu_layers = 0
        config.llm.flash_attn = False
        print("MODE: CPU-only (simulating target hardware)")
    else:
        config.llm.n_gpu_layers = -1
        config.llm.flash_attn = True
        print("MODE: GPU (dev machine)")

    # Query expansion
    if args.no_expand:
        config.query_expansion.enabled = False
        print("Query expansion: DISABLED")
    elif args.expand_mode:
        config.query_expansion.mode = args.expand_mode
        print(f"Query expansion: {args.expand_mode}")
    else:
        print(f"Query expansion: {config.query_expansion.mode}")

    # Disable cache so each question gets a fresh answer
    config.cache.enabled = False

    print(f"Model: {Path(config.llm.model_path).name}")
    print(f"final_top_k: {config.retriever.final_top_k}")
    print(f"rerank_top_k: {config.retriever.rerank_top_k}")
    print(f"n_ctx: {config.llm.n_ctx}")
    print()

    pipeline = Pipeline(config)
    pipeline.load()

    # Check docs
    docs = pipeline.list_documents()
    if not docs:
        print("ERROR: No documents indexed. Ingest Jane Eyre first via UI.")
        pipeline.unload()
        return

    print(f"Documents indexed: {[d.filename for d in docs]}")
    print(f"Total chunks: {sum(d.num_chunks for d in docs)}")
    print("=" * 90)
    print()

    results = []
    timing_sums: dict[str, float] = {}

    for q in questions:
        qid = q["id"]
        question = q["question"]
        expected = q["answer"]
        difficulty = q["difficulty"]

        print(f"Q{qid:02d} [{difficulty}]: {question}")

        try:
            result = pipeline.query(question)
            answer = result.answer
            t = result.timings

            total_ms = t.get("total_ms", 0)

            # Accumulate timing sums for averages
            for key, val in t.items():
                if key not in ("total_ms", "memory_mb"):
                    timing_sums[key] = timing_sums.get(key, 0) + val

            # Check if answer seems relevant
            is_not_found = "not found" in answer.lower() or "no information" in answer.lower()

            # Show answer and timing breakdown
            print(f"  Answer:   {answer[:200]}")
            print(f"  Expected: {expected[:200]}")
            status = "FAIL" if is_not_found else "OK"
            print(f"  Status: {status} | Total: {total_ms:.0f}ms", end="")

            # Per-step breakdown
            steps = []
            for key in ["embed_query_ms", "query_expansion_ms", "retrieve_ms",
                        "rerank_ms", "neighbor_expand_ms", "build_context_ms",
                        "llm_generate_ms"]:
                if key in t:
                    short = key.replace("_ms", "").replace("_", " ")
                    steps.append(f"{short}={t[key]:.0f}")
            if steps:
                print(f" [{', '.join(steps)}]", end="")

            if result.chunks:
                top = result.chunks[0]
                print(f" | top_chunk: p{top.chunk.page_number}")
            else:
                print()
            print()

            results.append({
                "id": qid,
                "difficulty": difficulty,
                "not_found": is_not_found,
                "answer": answer,
                "time_ms": total_ms,
                "timings": {k: v for k, v in t.items() if k != "memory_mb"},
            })

        except Exception as e:
            print(f"  ERROR: {e}\n")
            results.append({
                "id": qid,
                "difficulty": difficulty,
                "not_found": True,
                "answer": f"ERROR: {e}",
                "time_ms": 0,
                "timings": {},
            })

    pipeline.unload()

    # Summary
    print("=" * 90)
    print("SUMMARY")
    print("=" * 90)
    total = len(results)
    not_found = sum(1 for r in results if r["not_found"])
    answered = total - not_found
    total_time = sum(r["time_ms"] for r in results)
    avg_time = total_time / total if total > 0 else 0

    print(f"Answered: {answered}/{total} ({answered/total*100:.0f}%)")
    print(f"Avg time per query: {avg_time:.0f}ms")
    print(f"Total eval time: {total_time/1000:.1f}s")

    # Average timing breakdown
    if timing_sums:
        print(f"\nAvg timing breakdown (ms):")
        for key in ["embed_query_ms", "query_expansion_ms", "retrieve_ms",
                     "rerank_ms", "neighbor_expand_ms", "build_context_ms",
                     "llm_generate_ms"]:
            if key in timing_sums:
                short = key.replace("_ms", "").replace("_", " ")
                print(f"  {short:20s}: {timing_sums[key]/total:7.0f}ms")
        print(f"  {'TOTAL':20s}: {sum(timing_sums.values())/total:7.0f}ms")

    if not_found > 0:
        print(f"\nFailed questions:")
        for r in results:
            if r["not_found"]:
                print(f"  Q{r['id']:02d} [{r['difficulty']}]: {r.get('answer', '')[:80]}")

    # Save results
    results_path = ROOT / "data" / "eval_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps({
        "config": {
            "model": Path(config.llm.model_path).name,
            "cpu_mode": args.cpu,
            "expand_mode": config.query_expansion.mode if config.query_expansion.enabled else "disabled",
            "final_top_k": config.retriever.final_top_k,
            "rerank_top_k": config.retriever.rerank_top_k,
        },
        "summary": {
            "answered": answered,
            "total": total,
            "answer_rate": answered / total,
            "avg_time_ms": avg_time,
        },
        "results": results,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResults saved to: {results_path}")


if __name__ == "__main__":
    main()
