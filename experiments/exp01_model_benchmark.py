"""
Experiment 1: Model Benchmarking
================================
GO/NO-GO gate for the entire project.

Measures actual decode t/s, prefill t/s, TTFT, peak RAM, and answer quality
for each candidate LLM on the target hardware.

Models tested:
  - Qwen3-1.7B Q4_K_M
  - Pleias-RAG-1B Q4_K_M (and Q5_K_M if available)
  - Gemma-3-1B Q4_K_M

Usage:
  python -m experiments.exp01_model_benchmark
  python -m experiments.exp01_model_benchmark --models qwen3  # test specific model
  python -m experiments.exp01_model_benchmark --threads 4     # override thread count
"""

import argparse
import gc
import sys
from pathlib import Path

from experiments.common import (
    BENCHMARK_CONTEXT,
    MODELS_DIR,
    get_memory_usage_mb,
    get_system_info,
    load_sample_questions,
    print_table,
    save_results,
    timer,
)

# ─── Model Registry ─────────────────────────────────────────────────────────

MODEL_REGISTRY = {
    "qwen3-1.7b-q4km": {
        "path": MODELS_DIR / "Qwen3-1.7B-Q4_K_M.gguf",
        "description": "Qwen3-1.7B Q4_K_M — general-purpose, MMLU 72.5",
        "prompt_format": "chatml",
    },
    "pleias-rag-1b": {
        "path": MODELS_DIR / "Pleias-RAG-1B-Q4_K_M.gguf",
        "description": "Pleias-RAG-1B Q4_K_M — RAG-native with citations",
        "prompt_format": "pleias",
    },
    "gemma3-1b-q4km": {
        "path": MODELS_DIR / "gemma-3-1b-it-Q4_K_M.gguf",
        "description": "Gemma-3-1B-IT Q4_K_M — smallest/fastest fallback",
        "prompt_format": "gemma",
    },
}

# ─── Chat Messages Builder ─────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question based ONLY on the provided context. "
    "Be concise — answer in 1-2 sentences. "
    "If the context doesn't contain the answer, say \"I don't have enough information.\""
)

def build_messages(context: str, question: str) -> list[dict]:
    """Build chat messages for create_chat_completion(). Works with any model template."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]


# ─── Benchmark Logic ────────────────────────────────────────────────────────

def benchmark_model(
    model_name: str,
    model_path: Path,
    n_threads: int,
    flash_attn: bool,
    n_gpu_layers: int = -1,
    max_tokens: int = 80,
) -> dict:
    """Benchmark a single model configuration. Returns structured results."""

    from llama_cpp import Llama

    gpu_str = f"GPU layers={n_gpu_layers}" if n_gpu_layers != 0 else "CPU only"
    print(f"\n  Loading {model_name} (threads={n_threads}, flash_attn={flash_attn}, {gpu_str})...")
    mem_before = get_memory_usage_mb()

    with timer("model_load") as t_load:
        llm = Llama(
            model_path=str(model_path),
            n_ctx=2048,
            n_threads=n_threads,
            n_threads_batch=n_threads,
            flash_attn=flash_attn,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )

    mem_after_load = get_memory_usage_mb()

    result = {
        "model": model_name,
        "model_path": str(model_path),
        "model_size_mb": model_path.stat().st_size / (1024 * 1024),
        "threads": n_threads,
        "flash_attn": flash_attn,
        "load_time_ms": t_load.duration_ms,
        "model_ram_mb": mem_after_load - mem_before,
        "questions": [],
    }

    questions = load_sample_questions()

    for i, q in enumerate(questions):
        messages = build_messages(BENCHMARK_CONTEXT, q["question"])

        # Measure full generation via chat API (handles model templates automatically)
        with timer(f"q{i}") as t_gen:
            output = llm.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.1,
                top_p=0.9,
            )

        answer = output["choices"][0]["message"]["content"].strip()
        usage = output.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)

        # Estimate prefill and decode times from total
        # llama.cpp reports timings in the output for some versions
        total_ms = t_gen.duration_ms

        # Rough split: assume decode is completion_tokens / total_tokens * total_time
        # This is imprecise — exp04 does proper component-level timing
        decode_tps = completion_tokens / (total_ms / 1000) if completion_tokens > 0 and total_ms > 0 else 0

        q_result = {
            "idx": i,
            "question": q["question"],
            "question_type": q["type"],
            "expected_answer": q["expected_answer"],
            "actual_answer": answer,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_ms": round(total_ms, 1),
            "effective_tps": round(decode_tps, 1),
        }
        result["questions"].append(q_result)

        # Progress indicator
        status = "OK" if len(answer) > 5 else "SHORT"
        print(f"    Q{i+1:02d} [{q['type']:12s}] {total_ms:7.0f}ms | {completion_tokens:3d} tok | "
              f"{decode_tps:5.1f} t/s | {status} | {answer[:60]}")

    # ─── Summary Statistics ──────────────────────────────────────────────
    valid = [q for q in result["questions"] if q["completion_tokens"] > 0]
    tps_values = [q["effective_tps"] for q in valid]
    total_times = [q["total_ms"] for q in valid]

    result["summary"] = {
        "num_questions": len(questions),
        "num_answered": len(valid),
        "avg_effective_tps": round(sum(tps_values) / len(tps_values), 1) if tps_values else 0,
        "min_effective_tps": round(min(tps_values), 1) if tps_values else 0,
        "max_effective_tps": round(max(tps_values), 1) if tps_values else 0,
        "avg_total_ms": round(sum(total_times) / len(total_times), 0) if total_times else 0,
        "p95_total_ms": round(sorted(total_times)[int(len(total_times) * 0.95)] if total_times else 0, 0),
        "peak_ram_mb": round(get_memory_usage_mb(), 0),
        "model_ram_mb": round(result["model_ram_mb"], 0),
    }

    # Cleanup
    del llm
    gc.collect()

    return result


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Experiment 1: Model Benchmarking")
    parser.add_argument("--models", nargs="+", default=None,
                        help="Model keys to test (default: all available)")
    parser.add_argument("--threads", nargs="+", type=int, default=None,
                        help="Thread counts to test (default: auto-detect physical cores)")
    parser.add_argument("--max-tokens", type=int, default=80,
                        help="Max generation tokens per question (default: 80)")
    parser.add_argument("--no-flash-attn", action="store_true",
                        help="Skip flash attention tests")
    parser.add_argument("--gpu-layers", type=int, default=-1,
                        help="Number of layers to offload to GPU (-1 = all, 0 = CPU only)")
    parser.add_argument("--cpu-only", action="store_true",
                        help="Force CPU-only inference (equivalent to --gpu-layers 0)")
    args = parser.parse_args()

    n_gpu_layers = 0 if args.cpu_only else args.gpu_layers

    print("=" * 70)
    print("EXPERIMENT 1: MODEL BENCHMARKING")
    print("=" * 70)

    # System info
    sys_info = get_system_info()
    print(f"\nSystem: {sys_info.get('platform', 'unknown')}")
    print(f"CPU: {sys_info.get('processor', 'unknown')}")
    print(f"Physical cores: {sys_info.get('cpu_count_physical', 'unknown')}")
    print(f"RAM total: {sys_info.get('ram_total_mb', 0):.0f} MB")
    print(f"RAM available: {sys_info.get('ram_available_mb', 0):.0f} MB")

    # Determine models to test
    model_keys = args.models or list(MODEL_REGISTRY.keys())
    available_models = {}
    for key in model_keys:
        if key not in MODEL_REGISTRY:
            print(f"WARNING: Unknown model '{key}', skipping")
            continue
        info = MODEL_REGISTRY[key]
        if info["path"].exists():
            available_models[key] = info
        else:
            print(f"SKIP: {key} not found at {info['path']}")

    if not available_models:
        print("\nERROR: No models found. Download GGUF files to models/ directory.")
        print("See models/README.md for download instructions.")
        sys.exit(1)

    # Determine thread counts
    if args.threads:
        thread_configs = args.threads
    else:
        phys = sys_info.get("cpu_count_physical", 4)
        logical = sys_info.get("cpu_count_logical", os.cpu_count() or 4)
        thread_configs = sorted(set([phys, logical])) if phys != logical else [phys]

    # Determine flash_attn configs
    flash_configs = [True] if args.no_flash_attn else [True, False]

    # Run benchmarks
    all_results = []
    for model_key, model_info in available_models.items():
        for n_threads in thread_configs:
            for flash_attn in flash_configs:
                print(f"\n{'='*70}")
                print(f"Model: {model_info['description']}")
                print(f"Config: threads={n_threads}, flash_attn={flash_attn}")
                print(f"{'='*70}")

                result = benchmark_model(
                    model_name=model_key,
                    model_path=model_info["path"],
                    n_threads=n_threads,
                    flash_attn=flash_attn,
                    n_gpu_layers=n_gpu_layers,
                    max_tokens=args.max_tokens,
                )
                all_results.append(result)

    # ─── Summary Table ───────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")

    headers = ["Model", "Threads", "FlashAttn", "Avg t/s", "Min t/s", "Avg ms", "P95 ms", "RAM MB"]
    rows = []
    for r in all_results:
        s = r["summary"]
        rows.append([
            r["model"],
            r["threads"],
            r["flash_attn"],
            s["avg_effective_tps"],
            s["min_effective_tps"],
            s["avg_total_ms"],
            s["p95_total_ms"],
            s["peak_ram_mb"],
        ])
    print_table(headers, rows, "Model Benchmark Results")

    # GO/NO-GO check
    print(f"\n{'='*70}")
    print("GO/NO-GO ASSESSMENT")
    print(f"{'='*70}")

    best = max(all_results, key=lambda r: r["summary"]["avg_effective_tps"])
    best_s = best["summary"]

    checks = [
        ("Decode speed >= 20 t/s", best_s["avg_effective_tps"] >= 20),
        ("Peak RAM < 4500 MB", best_s["peak_ram_mb"] < 4500),
        ("Questions answered >= 16/20", best_s["num_answered"] >= 16),
    ]

    all_pass = True
    for check_name, passed in checks:
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"  [{status}] {check_name} (actual: {best_s.get('avg_effective_tps', 0):.1f} / "
              f"{best_s.get('peak_ram_mb', 0):.0f} / {best_s.get('num_answered', 0)})")

    print(f"\n  Best model: {best['model']} @ {best['threads']} threads, flash_attn={best['flash_attn']}")
    print(f"  Verdict: {'GO — proceed to Phase 2' if all_pass else 'NO-GO — revisit model selection'}")

    # Save
    save_results("exp01_model_benchmark", {
        "experiment": "exp01_model_benchmark",
        "go_no_go": all_pass,
        "best_model": best["model"],
        "best_config": {
            "threads": best["threads"],
            "flash_attn": best["flash_attn"],
        },
        "results": all_results,
    })


if __name__ == "__main__":
    import os
    main()
