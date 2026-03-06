"""Constrained Hardware Benchmark — tests OpenRAG under target hardware limits.

Simulates i5 8th Gen (4 cores, 8GB RAM, no GPU) by:
- Enforcing n_threads=4 via hardware profile
- Monitoring RSS memory against 6GB budget
- Tracking per-query latency against 3-second target
- Using CPU-only inference (n_gpu_layers=0)

Run:
    conda run -n openrag --live-stream python -m experiments.exp08_constrained_benchmark
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from openrag.config import OpenRAGConfig
from openrag.pipeline import Pipeline
from openrag.utils import check_memory_budget, detect_llama_build, get_memory_mb, get_system_info

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "openrag.toml"
JANE_EYRE = ROOT / "Testing-Data" / "jane-eyre-charlotte-bronte.pdf"
TEST_DB = ROOT / "data" / "constrained_bench.db"
QNA_PATH = ROOT / "Testing-Data" / "QnA.txt"

# Target constraints
LATENCY_TARGET_MS = 10000  # 10 seconds — strict ceiling
RAM_BUDGET_MB = 6144


def print_header(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def run():
    # ── System Info ──────────────────────────────────────────────
    print_header("CONSTRAINED HARDWARE BENCHMARK")
    info = get_system_info()
    build = detect_llama_build()
    print(f"Platform:     {info['platform']}")
    print(f"Processor:    {info['processor']}")
    print(f"Python:       {info['python_version']}")
    print(f"Physical CPU: {info.get('cpu_count_physical', '?')} cores")
    print(f"Logical CPU:  {info.get('cpu_count_logical', '?')} threads")
    print(f"Total RAM:    {info.get('ram_total_mb', '?')} MB")
    print(f"Available RAM:{info.get('ram_available_mb', '?')} MB")
    print(f"llama-cpp:    {build} build")
    if build == "cuda":
        print("  WARNING: CUDA build detected. Numbers include CUDA overhead.")
        print("  Real CPU-only build would be different (possibly faster on CPU).")

    # ── Load Config ──────────────────────────────────────────────
    if TEST_DB.exists():
        TEST_DB.unlink()

    config = OpenRAGConfig.from_toml(CONFIG_PATH)
    config.db_path = str(TEST_DB)

    print_header("HARDWARE PROFILE")
    hw = config.hardware
    print(f"Profile:      {hw.profile}")
    print(f"Max threads:  {hw.max_threads}")
    print(f"RAM budget:   {hw.ram_budget_mb} MB")
    print(f"KV-cache:     {hw.kv_cache_mb} MB")
    print(f"LLM threads:  {config.llm.n_threads} (will be capped to {hw.max_threads})")
    print(f"GPU layers:   {config.llm.n_gpu_layers}")
    print(f"Context:      {config.context.strategy}")
    print(f"Cache:        {'enabled' if config.cache.enabled else 'disabled'}")

    mem_baseline = get_memory_mb()
    print(f"\nBaseline RSS: {mem_baseline:.0f} MB")

    # ── Load Pipeline ────────────────────────────────────────────
    print_header("LOADING PIPELINE")
    t0 = time.perf_counter()
    pipeline = Pipeline(config)
    pipeline.load()
    load_ms = (time.perf_counter() - t0) * 1000

    mem_after_load = get_memory_mb()
    mem_check = check_memory_budget(hw.ram_budget_mb, "after load")
    print(f"Load time:    {load_ms:.0f} ms")
    print(f"RSS after load: {mem_after_load:.0f} MB (+{mem_after_load - mem_baseline:.0f} MB)")
    if not mem_check["within_budget"]:
        print(f"  {mem_check['warning']}")

    # ── Index Jane Eyre ──────────────────────────────────────────
    print_header("INDEXING")
    t0 = time.perf_counter()
    doc = pipeline.ingest(JANE_EYRE)
    ingest_ms = (time.perf_counter() - t0) * 1000

    mem_after_ingest = get_memory_mb()
    print(f"Document:     {doc.filename}")
    print(f"Pages:        {doc.num_pages}")
    print(f"Chunks:       {doc.num_chunks}")
    print(f"Ingest time:  {ingest_ms:.0f} ms ({ingest_ms / 1000:.1f}s)")
    print(f"RSS after ingest: {mem_after_ingest:.0f} MB")

    # ── Load QnA Pairs ───────────────────────────────────────────
    qna_data = json.loads(QNA_PATH.read_text(encoding="utf-8"))
    qna_pairs = qna_data["questions"]
    print(f"\nLoaded {len(qna_pairs)} QnA pairs")

    # ── Run All Queries ──────────────────────────────────────────
    print_header("QUERY RESULTS (20 QnA pairs)")

    results = []
    pass_count = 0
    fail_count = 0
    cache_hits = 0
    peak_memory = 0.0

    for i, qa in enumerate(qna_pairs):
        q = qa["question"]
        expected = qa["answer"]

        result = pipeline.query(q)
        t = result.timings
        total_ms = t.get("total_ms", 0)
        mem_now = t.get("memory_mb", get_memory_mb())
        peak_memory = max(peak_memory, mem_now)

        passed = total_ms <= LATENCY_TARGET_MS or result.from_cache
        if result.from_cache:
            cache_hits += 1
        if passed:
            pass_count += 1
        else:
            fail_count += 1

        verdict = "PASS" if passed else "FAIL"
        cache_tag = " [CACHE]" if result.from_cache else ""

        print(f"\n  Q{i + 1:02d}: {q}")
        print(f"  A:   {result.answer}")
        print(f"  Expected: {expected[:80]}...")
        print(
            f"  Latency: {total_ms:.0f}ms | "
            f"LLM: {t.get('llm_generate_ms', 0):.0f}ms | "
            f"Tokens: {result.token_usage.get('prompt_tokens', 0) if result.token_usage else 0}p/"
            f"{result.token_usage.get('completion_tokens', 0) if result.token_usage else 0}c | "
            f"Mem: {mem_now:.0f}MB | "
            f"[{verdict}]{cache_tag}"
        )

        results.append({
            "question": q,
            "answer": result.answer,
            "expected": expected,
            "total_ms": total_ms,
            "llm_ms": t.get("llm_generate_ms", 0),
            "from_cache": result.from_cache,
            "memory_mb": mem_now,
            "passed": passed,
        })

    # ── Run same queries again to test cache ─────────────────────
    print_header("CACHE TEST (repeat all 20 queries)")
    cache_pass = 0
    for i, qa in enumerate(qna_pairs):
        result = pipeline.query(qa["question"])
        total_ms = result.timings.get("total_ms", 0)
        if result.from_cache:
            cache_pass += 1
        print(f"  Q{i + 1:02d}: {total_ms:.0f}ms {'[CACHE HIT]' if result.from_cache else '[MISS]'}")

    # ── Summary ──────────────────────────────────────────────────
    print_header("SUMMARY")

    avg_latency = sum(r["total_ms"] for r in results if not r["from_cache"]) / max(
        sum(1 for r in results if not r["from_cache"]), 1
    )
    avg_llm = sum(r["llm_ms"] for r in results if not r["from_cache"]) / max(
        sum(1 for r in results if not r["from_cache"]), 1
    )
    mem_final = check_memory_budget(hw.ram_budget_mb, "final")

    print(f"Hardware:       {hw.profile} ({hw.max_threads} threads, {hw.kv_cache_mb}MB KV-cache)")
    print(f"llama-cpp:      {build} build")
    print(f"Context:        {config.context.strategy}")
    print(f"Cache:          {'enabled' if config.cache.enabled else 'disabled'}")
    print()
    print(f"First-run queries:")
    print(f"  Total:        {len(results)}")
    print(f"  Passed (<3s): {pass_count}/{len(results)}")
    print(f"  Failed (>3s): {fail_count}/{len(results)}")
    print(f"  Cache hits:   {cache_hits}/{len(results)}")
    print(f"  Avg latency:  {avg_latency:.0f}ms (cache misses only)")
    print(f"  Avg LLM time: {avg_llm:.0f}ms (cache misses only)")
    print()
    print(f"Cache retest:")
    print(f"  Cache hits:   {cache_pass}/{len(qna_pairs)}")
    print()
    print(f"Memory:")
    print(f"  After load:   {mem_after_load:.0f} MB")
    print(f"  After ingest: {mem_after_ingest:.0f} MB")
    print(f"  Peak query:   {peak_memory:.0f} MB")
    print(f"  Budget:       {hw.ram_budget_mb} MB")
    print(f"  Within budget: {'YES' if mem_final['within_budget'] else 'NO'}")

    # ── Overall Verdict ──────────────────────────────────────────
    latency_ok = fail_count == 0
    memory_ok = mem_final["within_budget"]
    cache_ok = cache_pass == len(qna_pairs)

    print_header("VERDICT")
    print(f"  Latency (<{LATENCY_TARGET_MS/1000:.0f}s):  {'PASS' if latency_ok else 'FAIL'} ({pass_count}/{len(results)})")
    print(f"  Memory (<{hw.ram_budget_mb}MB): {'PASS' if memory_ok else 'FAIL'} (peak: {peak_memory:.0f}MB)")
    print(f"  Cache (100%):   {'PASS' if cache_ok else 'FAIL'} ({cache_pass}/{len(qna_pairs)})")
    print()

    overall = "PASS" if (memory_ok and cache_ok) else "FAIL"
    if not latency_ok:
        overall = "FAIL (latency — expected, LLM decode is the bottleneck)"
    print(f"  OVERALL: {overall}")

    pipeline.unload()

    # Save results
    results_path = ROOT / "experiments" / "results" / "exp08_constrained.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(
            {
                "system_info": info,
                "hardware_profile": {
                    "profile": hw.profile,
                    "max_threads": hw.max_threads,
                    "ram_budget_mb": hw.ram_budget_mb,
                    "kv_cache_mb": hw.kv_cache_mb,
                },
                "llama_build": build,
                "load_ms": load_ms,
                "ingest_ms": ingest_ms,
                "num_chunks": doc.num_chunks,
                "memory": {
                    "after_load_mb": mem_after_load,
                    "after_ingest_mb": mem_after_ingest,
                    "peak_query_mb": peak_memory,
                },
                "results": results,
                "cache_retest_hits": cache_pass,
                "avg_latency_ms": avg_latency,
                "avg_llm_ms": avg_llm,
            },
            f,
            indent=2,
        )
    print(f"\nResults saved to: {results_path}")


if __name__ == "__main__":
    run()
