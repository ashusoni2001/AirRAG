"""Phase 3 Benchmark: Measure the impact of all acceleration techniques.

Tests:
1. Baseline query (no cache, full_chunks context)
2. Semantic cache hit (second identical query)
3. Key sentences context compression (fewer tokens)
4. LlamaRAMCache prefix matching (consecutive queries share system prompt)
5. TurboRAG warmup (pre-computed chunk KV states)
"""
import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from openrag.config import OpenRAGConfig
from openrag.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "openrag.toml"
JANE_EYRE = ROOT / "Testing-Data" / "jane-eyre-charlotte-bronte.pdf"
TEST_DB = ROOT / "data" / "phase3_bench.db"
QNA_PATH = ROOT / "Testing-Data" / "QnA.txt"

# Load QnA pairs
import json

qna_text = QNA_PATH.read_text(encoding="utf-8")
QNA_PAIRS = json.loads(qna_text)


def run_benchmark():
    # Clean up
    if TEST_DB.exists():
        TEST_DB.unlink()

    config = OpenRAGConfig.from_toml(CONFIG_PATH)
    config.db_path = str(TEST_DB)

    print("=" * 60)
    print("Phase 3 Acceleration Benchmark")
    print("=" * 60)

    # ── Setup: Index Jane Eyre ────────────────────────────────────────
    print("\n--- Loading pipeline ---")
    pipeline = Pipeline(config)
    pipeline.load()

    print(f"Config: context_strategy={config.context.strategy}, cache={config.cache.enabled}")

    print(f"\n--- Indexing: {JANE_EYRE.name} ---")
    t0 = time.perf_counter()
    doc = pipeline.ingest(JANE_EYRE)
    ingest_ms = (time.perf_counter() - t0) * 1000
    print(f"Indexed: {doc.num_pages} pages, {doc.num_chunks} chunks, {ingest_ms:.0f}ms")

    # ── Test 1: Baseline queries (cold cache) ────────────────────────
    print("\n" + "=" * 60)
    print("TEST 1: Baseline queries (semantic cache cold)")
    print("=" * 60)

    test_questions = [q["question"] for q in QNA_PAIRS[:5]]
    expected_answers = {q["question"]: q["answer"] for q in QNA_PAIRS[:5]}

    for q in test_questions:
        result = pipeline.query(q)
        t = result.timings
        print(f"\nQ: {q}")
        print(f"A: {result.answer}")
        print(f"   Cache hit: {result.from_cache}")
        if result.token_usage:
            print(f"   Prompt tokens: {result.token_usage.get('prompt_tokens', 0)}")
        print(
            f"   Timings: embed={t.get('embed_query_ms', 0):.0f}ms "
            f"retrieve={t.get('retrieve_ms', 0):.0f}ms "
            f"rerank={t.get('rerank_ms', 0):.0f}ms "
            f"llm={t.get('llm_generate_ms', 0):.0f}ms "
            f"total={t.get('total_ms', 0):.0f}ms"
        )

    # ── Test 2: Semantic cache hits (repeat same questions) ──────────
    print("\n" + "=" * 60)
    print("TEST 2: Semantic cache hits (repeat queries)")
    print("=" * 60)

    for q in test_questions:
        result = pipeline.query(q)
        t = result.timings
        print(f"\nQ: {q}")
        print(f"   Cache hit: {result.from_cache}")
        print(
            f"   Timings: embed={t.get('embed_query_ms', 0):.0f}ms "
            f"cache_lookup={t.get('cache_lookup_ms', 0):.0f}ms "
            f"total={t.get('total_ms', 0):.0f}ms"
        )

    # ── Test 3: LlamaRAMCache prefix matching ────────────────────────
    # Running different questions that share the same system prompt prefix
    print("\n" + "=" * 60)
    print("TEST 3: Prefix matching (different questions, same system prompt)")
    print("=" * 60)

    # Clear semantic cache so we don't get cache hits
    pipeline._store.clear_cache()

    extra_questions = [q["question"] for q in QNA_PAIRS[5:10]]
    for i, q in enumerate(extra_questions):
        result = pipeline.query(q)
        t = result.timings
        print(f"\nQ{i+1}: {q}")
        print(f"A: {result.answer}")
        if result.token_usage:
            print(f"   Prompt tokens: {result.token_usage.get('prompt_tokens', 0)}")
        print(
            f"   Timings: llm={t.get('llm_generate_ms', 0):.0f}ms "
            f"total={t.get('total_ms', 0):.0f}ms"
        )

    # ── Test 4: TurboRAG warmup ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("TEST 4: TurboRAG warmup (pre-computing chunk KV states)")
    print("=" * 60)

    # Clear semantic cache
    pipeline._store.clear_cache()

    # Warm up top chunks (limited to save time)
    print("Warming up first 20 chunks...")
    t0 = time.perf_counter()
    n = pipeline.warmup_turborag(max_chunks=20)
    warmup_ms = (time.perf_counter() - t0) * 1000
    print(f"Warmed up {n} chunks in {warmup_ms:.0f}ms")

    # Now run queries that might hit warmed chunks
    print("\nQuerying after warmup:")
    for q in test_questions[:3]:
        result = pipeline.query(q)
        t = result.timings
        print(f"\nQ: {q}")
        print(f"A: {result.answer}")
        print(
            f"   Timings: llm={t.get('llm_generate_ms', 0):.0f}ms "
            f"total={t.get('total_ms', 0):.0f}ms"
        )

    # ── Summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Context strategy: {config.context.strategy}")
    print(f"Semantic cache: {'enabled' if config.cache.enabled else 'disabled'}")
    print(f"LlamaRAMCache: enabled (2GB)")
    print(f"TurboRAG warmup: {n} chunks")

    pipeline.unload()
    print("\n--- Benchmark complete ---")


if __name__ == "__main__":
    run_benchmark()
