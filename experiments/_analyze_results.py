"""Analyze experiment results."""
import json
import sys
from pathlib import Path

results_dir = Path("E:/ML_WORK/ML_WORK/OpenRAG/experiments/results")

# === EXP01 ===
exp01_files = sorted(results_dir.glob("exp01_*.json"))
if exp01_files:
    d = json.load(open(exp01_files[-1]))
    print("=" * 70)
    print("EXP01: MODEL BENCHMARK")
    print("=" * 70)
    print(f"GO/NO-GO: {d['go_no_go']}")
    print(f"Best model: {d['best_model']}")
    print(f"Best config: {d['best_config']}")
    print()

    seen = set()
    for r in d['results']:
        key = (r['model'], r['threads'], r['flash_attn'])
        if key in seen:
            continue
        seen.add(key)
        tps_list = [q['effective_tps'] for q in r['questions']]
        avg_tps = sum(tps_list) / len(tps_list) if tps_list else 0
        max_tps = max(tps_list) if tps_list else 0
        min_tps = min(tps_list) if tps_list else 0
        avg_ms = sum(q['total_ms'] for q in r['questions']) / len(r['questions'])
        print(f"  {r['model']:30s} | threads={r['threads']:2d} | flash={str(r['flash_attn']):5s} | "
              f"avg_tps={avg_tps:5.1f} | min={min_tps:.1f} max={max_tps:.1f} | "
              f"avg_ms={avg_ms:.0f} | ram={r['model_ram_mb']:.0f}MB")

    # Check Qwen thinking issue
    print("\n  Sample answers (first 3):")
    for q in d['results'][0]['questions'][:3]:
        ans = q['actual_answer'][:100]
        print(f"    Q: {q['question'][:60]}")
        print(f"    A: {ans}...")
        print(f"    TPS: {q['effective_tps']}, Tokens: {q['completion_tokens']}, Time: {q['total_ms']:.0f}ms")
        print()

# === EXP02 ===
exp02_files = sorted(results_dir.glob("exp02_*.json"))
if exp02_files:
    d = json.load(open(exp02_files[-1]))
    print("=" * 70)
    print("EXP02: EMBEDDING + RETRIEVAL")
    print("=" * 70)
    cs = d['corpus_stats']
    es = d['embedding_stats']
    rs = d['retrieval_summary']
    print(f"  Corpus: {cs['num_chunks']} chunks from {cs['num_files']} file(s), parsed in {cs['parse_time_ms']/1000:.1f}s")
    print(f"  Embedding: {es['model_name']}, {es['embedding_dim']}d")
    print(f"    Speed: {es['chunks_per_sec']:.1f} chunks/sec (target >=50)")
    print(f"    Query embed: {es['query_embed_avg_ms']:.1f}ms avg (target <50ms)")
    print(f"    RAM: {es['embedding_ram_mb']:.0f}MB")
    print(f"  Retrieval:")
    print(f"    BM25:   Recall@10={rs['bm25']['avg_recall_10']:.3f}  MRR={rs['bm25']['avg_mrr']:.3f}  Latency={rs['bm25']['avg_latency_ms']:.2f}ms")
    print(f"    Dense:  Recall@10={rs['dense']['avg_recall_10']:.3f}  MRR={rs['dense']['avg_mrr']:.3f}  Latency={rs['dense']['avg_latency_ms']:.2f}ms")
    print(f"    Hybrid: Recall@10={rs['hybrid']['avg_recall_10']:.3f}  MRR={rs['hybrid']['avg_mrr']:.3f}  Latency={rs['hybrid']['avg_latency_ms']:.2f}ms")

    # Pass/fail
    print(f"\n  PASS/FAIL:")
    print(f"    Embedding speed >=50 chunks/sec: {'PASS' if es['chunks_per_sec'] >= 50 else 'FAIL'} ({es['chunks_per_sec']:.1f})")
    print(f"    Query embed <50ms:              {'PASS' if es['query_embed_avg_ms'] < 50 else 'FAIL'} ({es['query_embed_avg_ms']:.1f}ms)")
    print(f"    BM25 search <20ms:              {'PASS' if rs['bm25']['avg_latency_ms'] < 20 else 'FAIL'} ({rs['bm25']['avg_latency_ms']:.2f}ms)")
    print(f"    Dense search <100ms:            {'PASS' if rs['dense']['avg_latency_ms'] < 100 else 'FAIL'} ({rs['dense']['avg_latency_ms']:.2f}ms)")
    print(f"    Hybrid Recall@10 >=0.70:        {'PASS' if rs['hybrid']['avg_recall_10'] >= 0.70 else 'FAIL'} ({rs['hybrid']['avg_recall_10']:.3f})")

print("\n" + "=" * 70)
print("DONE")
