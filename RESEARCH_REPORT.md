# OpenRAG: Research Report & Novel Architecture Design
## Multi-Document RAG for Constrained Hardware (8GB RAM, No GPU, i5 8th Gen, Air-Gapped)

**Date:** March 2026
**Target Latency:** < 3 seconds (non-negotiable)
**Classification:** Internal Research Document

---

## Table of Contents
1. [Executive Summary](#1-executive-summary)
2. [Hardware Constraint Analysis](#2-hardware-constraint-analysis)
3. [LLM Model Selection](#3-llm-model-selection)
4. [Novel Retrieval Architecture](#4-novel-retrieval-architecture---beyond-vector-databases)
5. [Embedding & Reranking Stack](#5-embedding--reranking-stack)
6. [Inference Optimization](#6-inference-optimization)
7. [Document Processing Pipeline](#7-document-processing-pipeline)
8. [The OpenRAG Architecture (Novel)](#8-the-openrag-architecture-novel)
9. [Latency Budget Breakdown](#9-latency-budget-breakdown)
10. [Memory Budget](#10-memory-budget)
11. [Technology Stack](#11-technology-stack)
12. [Risk Analysis & Mitigations](#12-risk-analysis--mitigations)
13. [Sources](#13-sources)

---

## 1. Executive Summary

After extensive research across the latest LLM landscape (2025-2026), retrieval architectures,
inference optimizations, and edge deployment patterns, we propose **OpenRAG** — a novel
multi-document RAG system specifically engineered for constrained, air-gapped hardware.

### Key Innovation: "Tiered Retrieval with Compressed Generation" (TRCG)

The traditional RAG pipeline (embed → vector search → stuff context → generate) **cannot meet
sub-3-second latency on an i5 8th Gen CPU with 8GB RAM** using standard approaches. A 3B model
at Q4_K_M generates ~15-22 tokens/sec on this hardware, meaning a 150-token answer takes
~7-10 seconds for generation alone.

**Our novel approach inverts the problem:**

1. **Pre-computed Answer Fragments** — During indexing, we pre-generate compressed answer
   fragments for each chunk using the LLM. At query time, the LLM only needs to
   synthesize/select from pre-computed fragments, reducing generation to ~30-50 tokens.

2. **Three-Tier Retrieval** — BM25 (instant) → Compressed Dense Search (fast) →
   Cross-Encoder Rerank (precise). Each tier is a filter that reduces the candidate set,
   keeping total retrieval under 500ms.

3. **Prompt Caching + KV-Cache Reuse** — The system prompt and RAG template are pre-loaded
   into a persistent KV-cache. Each query only processes the retrieved context + question,
   saving 60-70% of prompt processing time.

4. **Adaptive Response Strategy** — For simple factual queries, bypass the LLM entirely
   and return the highest-confidence extracted answer directly from the reranker.
   Only invoke the LLM for synthesis/multi-hop queries.

**Projected Performance:** 1.5-2.8 seconds end-to-end for 80% of queries.

---

## 2. Hardware Constraint Analysis

### Target Hardware Profile
```
CPU:        Intel Core i5-8th Gen (Coffee Lake, 4C/8T or 6C/6T)
            - Supports: AVX2, FMA3, F16C, SSE4.2
            - Does NOT support: AVX-512
            - Base clock: ~2.8-3.0 GHz, Turbo: ~4.0 GHz
RAM:        8 GB DDR4 (likely 2666 MHz)
GPU:        None (integrated UHD 630 — unusable for LLM inference)
Storage:    Assumed SSD (SATA or NVMe) — critical for mmap model loading
Network:    NONE (air-gapped, fully offline)
OS:         Windows or Linux
```

### Real-World Available Memory
```
Total RAM:                           8,192 MB
OS + Background Services:          -1,500 MB (Windows) / -800 MB (Linux)
Available for Application:          6,692 MB (Windows) / 7,392 MB (Linux)
```

### Implications
- Maximum model size (with KV-cache + app overhead): **~4.0 GB on Windows, ~4.5 GB on Linux**
- This limits us to **≤3B parameter models at Q4_K_M** or **≤7B models at IQ2/Q2_K** (with significant quality loss)
- KV-cache for 4096 context at Q8_0 on a GQA model: ~250-500 MB
- We MUST budget for embedding model (~80-300 MB), vector index, and application overhead

---

## 3. LLM Model Selection

### Candidate Evaluation Matrix (March 2026)

| Model | Params | Context | MMLU | RAM (Q4_K_M) | Est. Speed (i5-8th) | RAG Suitability |
|-------|--------|---------|------|---------------|---------------------|----------------|
| **SmolLM3-3B** | 3B | 128K | ~65+ | ~1.9 GB | ~15-22 t/s | ★★★★★ |
| **Qwen3-1.7B** | 1.7B | 32K | ~58 | ~1.0 GB | ~25-35 t/s | ★★★★ |
| **Phi-4-mini** | 3.8B | 128K | ~70 | ~2.3 GB | ~12-18 t/s | ★★★★★ |
| **Qwen2.5-3B-Instruct** | 3B | 32K | ~65 | ~1.8 GB | ~15-22 t/s | ★★★★★ |
| **Llama 3.2-3B** | 3B | 128K | ~63 | ~1.9 GB | ~14-20 t/s | ★★★★ |
| **Gemma 3-1B** | 1B | 32K | ~52 | ~0.6 GB | ~35-45 t/s | ★★★ |
| **BitNet b1.58-2B-4T** | 2B | - | ~55 | ~0.5 GB | ~30-50 t/s* | ★★★ (experimental) |
| **DeepSeek-R1-Distill-1.5B** | 1.5B | 64K | ~55 | ~0.9 GB | ~22-30 t/s | ★★★ |

*BitNet uses bitnet.cpp, not llama.cpp. Speedups of 2.37x-6.17x over equivalent quantized models on x86.

### Primary Recommendation: SmolLM3-3B (Q4_K_M)

**Why SmolLM3-3B wins for this project:**
- **Released July 2025** — latest SOTA at 3B scale
- **Outperforms Llama-3.2-3B and Qwen2.5-3B** across 12 benchmarks
- **128K context window** — critical for RAG (can fit more retrieved chunks)
- **Runs on 4GB RAM minimum** — leaves ~3-4 GB for everything else
- **Multilingual** — supports 30+ languages
- **Fully open** (Apache 2.0 license)
- **Strong instruction following** — critical for faithful RAG answers
- Designed by HuggingFace specifically for edge/local deployment

### Fallback Recommendation: Qwen3-1.7B (Q4_K_M)
- If SmolLM3-3B proves too slow, drop to Qwen3-1.7B
- 40-50% faster inference at the cost of ~10% accuracy reduction
- Leaves even more RAM headroom

### Experimental Option: BitNet b1.58-2B-4T
- Microsoft's first production-grade 1-bit LLM (April 2025)
- Only ~500 MB model size at 2B parameters
- 2.37x-6.17x speedup on x86 CPUs vs equivalent quantized models
- Uses bitnet.cpp (separate inference framework)
- **Caveat:** Still marked as research/not recommended for production use
- **Watch this space** — could be the ideal solution by mid-2026

### Dual-Model Strategy (Novel)
Run TWO models for different purposes:
1. **Qwen3-1.7B (Q4_K_M, ~1.0 GB)** — Fast "classifier/router" model
   - Decides if query needs full RAG or can be answered from cached fragments
   - Generates query reformulations
   - Performs answer extraction from top-1 chunk (simple queries)
2. **SmolLM3-3B (Q4_K_M, ~1.9 GB)** — Quality "synthesizer" model
   - Only invoked for complex multi-hop queries
   - Generates synthesized answers from multiple chunks
   - Total: ~2.9 GB for both models — fits in budget

---

## 4. Novel Retrieval Architecture — Beyond Vector Databases

### Why Traditional Vector Search Alone Falls Short

Traditional vector-only retrieval has critical weaknesses for our use case:
- Dense embeddings miss exact keyword matches (entity names, codes, IDs)
- Single-vector representations lose fine-grained token-level information
- Vector databases (Milvus, Weaviate, Qdrant) are server-grade — too heavy for 8GB RAM
- FAISS works but adds a separate dependency and doesn't integrate with metadata

### The OpenRAG Three-Tier Retrieval System

```
                    TIER 1: LEXICAL (BM25)
                    ━━━━━━━━━━━━━━━━━━━━
                    Engine: SQLite FTS5
                    Latency: <10ms
                    Candidates: top-100
                    Memory: ~5-10 MB index
                    Strength: Exact matches, entity names, codes

                            ↓ (RRF merge)

                    TIER 2: SEMANTIC (Dense)
                    ━━━━━━━━━━━━━━━━━━━━━━
                    Engine: sqlite-vec (brute-force)
                    Embeddings: all-MiniLM-L6-v2 (ONNX INT8, 22M params)
                    Dims: 384 (or 256 via Matryoshka truncation)
                    Latency: <50ms for 100K chunks
                    Candidates: top-100
                    Memory: ~150 MB for 100K × 384-dim
                    Strength: Semantic similarity, paraphrasing

                            ↓ (RRF fusion → top-20)

                    TIER 3: PRECISION (Cross-Encoder Rerank)
                    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                    Engine: FlashRank (ONNX, ~4 MB model)
                    Or: ms-marco-MiniLM-L-6-v2 via FastEmbed
                    Latency: ~100-200ms for 20 candidates
                    Output: top-3 to top-5 chunks
                    Strength: Precise relevance scoring
```

### Why This Beats a Vector Database

| Aspect | Vector DB (e.g., ChromaDB) | OpenRAG Three-Tier |
|--------|---------------------------|-------------------|
| Dependencies | Python + chromadb + hnswlib | SQLite (built-in) + sqlite-vec (~100KB) |
| Memory overhead | 200-500 MB | <50 MB for engine |
| Exact match | Poor | Excellent (BM25) |
| Semantic match | Good | Good (dense) + Excellent (reranker) |
| Infrastructure | Separate process/DB | Single SQLite file |
| Offline-ready | Needs setup | Zero-config |
| Accuracy | Good | **49-67% better** (per Anthropic's contextual retrieval research) |

### Embedding-Free Retrieval Fallback (Ultra-Fast Path)

For simple keyword/entity queries, bypass embeddings entirely:
```
Query → BM25 (SQLite FTS5) → top-3 → Direct answer extraction → Response
Latency: <200ms total (no LLM needed for extractive answers)
```

### Hybrid Fusion: Reciprocal Rank Fusion (RRF)
```python
def reciprocal_rank_fusion(results_lists, k=60):
    """
    Fuse multiple ranked result lists using RRF.
    Parameter-free, proven effective across domains.
    """
    fused_scores = {}
    for results in results_lists:
        for rank, doc_id in enumerate(results):
            if doc_id not in fused_scores:
                fused_scores[doc_id] = 0
            fused_scores[doc_id] += 1.0 / (k + rank + 1)
    return sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
```

---

## 5. Embedding & Reranking Stack

### Embedding Model: all-MiniLM-L6-v2 (ONNX INT8)

| Property | Value |
|----------|-------|
| Parameters | 22M |
| Dimensions | 384 |
| Model size (ONNX INT8) | ~25 MB |
| Encoding speed (CPU) | ~2,500 queries/sec (FastEmbed) |
| MTEB Average | ~56 |
| Memory at runtime | ~80 MB |

**Why this model:**
- Smallest model with acceptable quality for retrieval
- ONNX INT8 via FastEmbed = 12x faster than raw PyTorch Transformers
- 384 dims = compact index (100K chunks × 384 × 4 bytes = ~150 MB)
- Zero PyTorch dependency (ONNX Runtime only, ~50 MB install)

**Alternative for higher accuracy:** bge-small-en-v1.5 (33M params, MTEB ~62, same 384 dims).
Slightly slower but noticeably better retrieval quality. Worth benchmarking.

### Reranking: FlashRank

| Property | Value |
|----------|-------|
| Model size | ~4 MB (smallest reranker in existence) |
| Dependencies | Zero (no Torch, no Transformers) |
| Latency | ~100-200ms for 20 candidates on CPU |
| Quality | Good — captures most reranking benefit |

**Why FlashRank:**
- Eliminates PyTorch/Transformers dependency entirely
- 4 MB model — negligible memory footprint
- Pure ONNX inference — runs on any CPU
- Proven in production RAG pipelines

**Upgrade path:** If 4 MB model isn't accurate enough, step up to
`cross-encoder/ms-marco-MiniLM-L-6-v2` via FastEmbed ONNX (~25 MB, better accuracy).

---

## 6. Inference Optimization

### Critical Techniques for Sub-3-Second Latency

#### 6.1 Prompt Caching (KV-Cache Persistence)
```
First query:   Process system prompt (500 tokens) = ~2-3 seconds → Cache to disk
Second query+: Load cached KV state = <100ms
Savings:        2-3 seconds per query after first
```
llama.cpp supports `--prompt-cache <file>` natively. This is the **single biggest latency win**.

#### 6.2 KV-Cache Quantization
```
--cache-type-k q8_0 --cache-type-v q8_0
```
Halves KV-cache memory with negligible quality loss. Frees ~250 MB at 4K context.

#### 6.3 Flash Attention on CPU
```
-fa (--flash-attn)
```
Reduces memory for attention computation from O(N²) to O(N). Helps with prompt processing speed.

#### 6.4 Optimal Thread Configuration
```
i5-8th Gen (4C/8T): Use -t 4 (physical cores only, not HT)
i5-8th Gen (6C/6T): Use -t 6
```
Hyperthreads hurt more than help for inference — they compete for cache.

#### 6.5 Constrained Generation
- Limit `max_tokens` to 150-200 (RAG answers should be concise)
- Use `stop` sequences to terminate early
- At 18 t/s, 150 tokens = ~8.3 seconds (TOO SLOW for naive approach)
- **This is why we need the pre-computed fragment strategy** (see Section 8)

#### 6.6 Speculative Decoding (Conditional)
If using dual-model strategy:
- Draft: Qwen3-0.6B or Gemma3-1B (very fast)
- Target: SmolLM3-3B
- Expected speedup: 1.3-1.5x on CPU
- Only worth it if target model is the bottleneck

---

## 7. Document Processing Pipeline

### PDF/DOCX Parsing: PyMuPDF (fitz)

| Property | Value |
|----------|-------|
| Install size | ~15 MB |
| Memory for 1000-page PDF | ~50 MB |
| Speed | ~2-5 seconds for 1000 pages |
| Table extraction | Built-in (v1.23+) |
| License | AGPL or commercial |

```python
# Memory-efficient streaming parser
import fitz

def stream_pages(pdf_path, batch_size=10):
    doc = fitz.open(pdf_path)
    for start in range(0, len(doc), batch_size):
        batch = []
        for page_num in range(start, min(start + batch_size, len(doc))):
            page = doc[page_num]
            text = page.get_text("text")
            tables = page.find_tables()
            batch.append({
                "page": page_num + 1,
                "text": text,
                "tables": [t.extract() for t in tables] if tables else []
            })
        yield batch
```

### Chunking Strategy: Hierarchical Semantic Chunking

**For 1000-page documents, we use a 3-level hierarchy:**

```
Level 0 (Document): Full document summary (1 per doc)
    ↓
Level 1 (Section): Section/chapter summaries (~50-100 per 1000-page doc)
    ↓
Level 2 (Chunk): Fine-grained chunks for retrieval (~1500-2500 per 1000-page doc)
```

**Chunk parameters:**
- **Primary chunks:** 512 tokens, 100-token overlap
- **Parent chunks:** 2048 tokens (for expanded context after retrieval)
- **Strategy:** Recursive character splitting respecting paragraph boundaries
- **Metadata per chunk:** document_id, page_number, section_title, chunk_index, parent_chunk_id

### Contextual Enrichment (Indexing-Time, Novel)

Before embedding, prepend context to each chunk:
```
Original:    "Revenue increased by 15% in Q3."
Enriched:    "[From: Acme Corp Annual Report 2024, Section: Financial Results, Page 47]
              Revenue increased by 15% in Q3."
```

This is a simplified version of Anthropic's Contextual Retrieval that doesn't require an LLM at
indexing time — we use the document structure (section titles, page numbers) instead.
For higher quality, optionally run the LLM over chunks during indexing (slow but one-time cost).

---

## 8. The OpenRAG Architecture (Novel)

### The Core Innovation: Pre-Computed Fragment + Adaptive Routing

The fundamental problem: **generating 150 tokens at 18 t/s = 8.3 seconds**. This blows our
3-second budget. We can't make the LLM faster (hardware constrained). So we must **generate
fewer tokens** at query time.

### Solution: Fragment-Augmented Retrieval and Synthesis (FARS)

#### Phase 1: Indexing Pipeline (One-time, offline)

```
Document
    │
    ├─→ PyMuPDF Parse (text + tables + metadata)
    │
    ├─→ Recursive Chunk (512 tokens, 100 overlap)
    │      │
    │      ├─→ Contextual Enrichment (section/page metadata prepended)
    │      │
    │      ├─→ Embed (FastEmbed, all-MiniLM-L6-v2, ONNX INT8)
    │      │      └─→ Store in sqlite-vec
    │      │
    │      ├─→ BM25 Index (SQLite FTS5)
    │      │
    │      └─→ [NOVEL] Pre-compute Answer Fragment
    │             │
    │             │  For each chunk, the LLM generates:
    │             │  1. A 2-3 sentence summary of the key facts
    │             │  2. 3-5 potential Q&A pairs extractable from this chunk
    │             │  └─→ Store in SQLite (chunk_id → fragments)
    │
    └─→ Document-level Summary (LLM generates 1 paragraph per document)
           └─→ Embed & store for document-level retrieval
```

**Indexing cost:** For a 1000-page document (~2000 chunks):
- Embedding: ~10-20 seconds
- BM25 indexing: ~2-5 seconds
- Fragment generation (2000 chunks × ~30s each): ~16 hours at 18 t/s
- **This is a one-time offline cost.** Documents are indexed once and queried many times.
- Can be parallelized across multiple machines or run overnight.

#### Phase 2: Query Pipeline (Real-time, <3 seconds)

```
User Query
    │
    ├─→ [50ms] Query Embedding (FastEmbed)
    │
    ├─→ [10ms] BM25 Search (SQLite FTS5) → top-100
    │
    ├─→ [50ms] Dense Search (sqlite-vec) → top-100
    │
    ├─→ [5ms] RRF Fusion → top-20
    │
    ├─→ [150ms] Cross-Encoder Rerank (FlashRank) → top-5
    │
    ├─→ [10ms] Load Pre-computed Fragments for top-5 chunks
    │
    ├─→ [50ms] Query Classification (heuristic or small model)
    │      │
    │      ├─→ SIMPLE (extractive): Return best matching fragment directly
    │      │   Total latency: ~325ms ⚡
    │      │
    │      └─→ COMPLEX (synthesis needed): Proceed to LLM
    │
    └─→ [1500-2500ms] LLM Synthesis (SmolLM3-3B)
           │
           │  Prompt: "Given these pre-computed summaries and facts from the
           │  source documents, synthesize a concise answer to: {query}
           │
           │  Fragment 1: {fragment_1}
           │  Fragment 2: {fragment_2}
           │  ...
           │
           │  Answer in 2-3 sentences, citing source pages."
           │
           │  Note: LLM only needs to generate ~30-50 tokens (synthesis/selection)
           │  instead of ~150 tokens (full answer from raw chunks)
           │  At 18 t/s: 50 tokens = ~2.8 seconds
           │
           └─→ Response with source citations
```

### Why FARS Works Under 3 Seconds

| Component | Traditional RAG | OpenRAG (FARS) |
|-----------|----------------|----------------|
| Retrieval | 200-500ms | 275ms |
| Prompt processing | 2-5s (long context) | 500ms (short prompt, cached prefix) |
| Token generation | 8-10s (150 tokens) | 1.5-2.8s (30-50 tokens) |
| **Total** | **10-15 seconds** | **1.5-2.8 seconds** ✅ |

**The key insight:** By pre-computing answer fragments at indexing time, we transform the
query-time task from "understand raw document chunks and generate a full answer" to
"select and lightly synthesize from pre-digested fragments." This reduces generation
from ~150 tokens to ~30-50 tokens — a 3-5x reduction.

### Query Classification: When to Skip the LLM

```python
def classify_query(query, top_fragment, rerank_score):
    """
    Determine if query can be answered without LLM synthesis.
    Returns: 'extractive' (fast path) or 'generative' (LLM path)
    """
    # High-confidence single-chunk answer
    if rerank_score > 0.92:
        return 'extractive'

    # Multi-hop indicators → needs synthesis
    multi_hop_signals = ['compare', 'difference', 'relationship',
                         'how does X relate to Y', 'summarize all']
    if any(signal in query.lower() for signal in multi_hop_signals):
        return 'generative'

    # Factual question with strong match
    if rerank_score > 0.75 and is_factual_question(query):
        return 'extractive'

    return 'generative'
```

**Expected distribution:** ~40-60% of queries are extractive (sub-500ms response).

---

## 9. Latency Budget Breakdown

### Best Case (Extractive Query, 40-60% of queries)
```
Query embedding:        50ms
BM25 search:            10ms
Dense search:           50ms
RRF fusion:              5ms
FlashRank rerank:      150ms
Fragment lookup:         10ms
Query classification:   50ms
─────────────────────────────
TOTAL:                 325ms ✅✅✅
```

### Average Case (Generative Query with Cached Prompt)
```
Query embedding:        50ms
BM25 search:            10ms
Dense search:           50ms
RRF fusion:              5ms
FlashRank rerank:      150ms
Fragment lookup:         10ms
Prompt construction:    20ms
KV-cache load:         100ms
Prompt processing:     300ms (~200 new tokens at ~700 t/s prefill)
Token generation:     1800ms (~35 tokens at ~18 t/s)
─────────────────────────────
TOTAL:                2495ms ✅✅
```

### Worst Case (Complex Multi-Hop, First Query, No Cache)
```
Query embedding:        50ms
BM25 search:            10ms
Dense search:           50ms
RRF fusion:              5ms
FlashRank rerank:      150ms
Fragment lookup:         10ms
Prompt construction:    20ms
System prompt process: 800ms (~500 tokens at ~700 t/s) + cache
Context processing:    400ms (~300 tokens at ~700 t/s)
Token generation:     2800ms (~50 tokens at ~18 t/s)
─────────────────────────────
TOTAL:                4305ms ⚠️ (only first query, subsequent < 3s)
```

**Mitigation for worst case:** Pre-warm the KV-cache on system startup. The first query
after startup pays the system prompt cost, all subsequent queries reuse the cache.

---

## 10. Memory Budget

### Windows Deployment (Conservative)
```
Component                          RAM Usage
─────────────────────────────────────────────
OS + Services                      1,500 MB
SmolLM3-3B (Q4_K_M, mmap)         1,900 MB
KV-Cache (4K ctx, Q8_0)             300 MB
Embedding Model (ONNX INT8)          80 MB
FlashRank Reranker                     4 MB
SQLite + FTS5 + sqlite-vec            50 MB
Vector Index (100K × 384-dim)        150 MB
Python Runtime + App                  500 MB
Fragment Cache                        200 MB
Buffer                                308 MB
─────────────────────────────────────────────
TOTAL                              4,992 MB → FITS IN 8 GB ✅
Free headroom:                     3,200 MB
```

### Linux Deployment (Optimal)
```
Component                          RAM Usage
─────────────────────────────────────────────
OS + Services                        800 MB
SmolLM3-3B (Q4_K_M, mmap)         1,900 MB
KV-Cache (4K ctx, Q8_0)             300 MB
Embedding Model (ONNX INT8)          80 MB
FlashRank Reranker                     4 MB
SQLite + FTS5 + sqlite-vec            50 MB
Vector Index (100K × 384-dim)        150 MB
Python Runtime + App                  400 MB
Fragment Cache                        200 MB
Buffer                              1,308 MB
─────────────────────────────────────────────
TOTAL                              5,192 MB → FITS IN 8 GB ✅
Free headroom:                     3,000 MB
```

### If Memory Becomes Tight: Drop-Down Strategy
1. Switch to Qwen3-1.7B (saves ~900 MB)
2. Reduce embedding dims to 256 (Matryoshka, saves ~50 MB)
3. Use Q3_K_M quantization (saves ~400 MB, ~2% quality loss)
4. Reduce fragment cache to LRU-50 (saves ~100 MB)

---

## 11. Technology Stack

### Core Stack (Zero-Cloud, Fully Offline)

| Layer | Technology | Why |
|-------|-----------|-----|
| **LLM Runtime** | llama-cpp-python | Fastest CPU inference, GGUF support, prompt caching |
| **LLM Model** | SmolLM3-3B Q4_K_M GGUF | Best 3B model, 128K context, Apache 2.0 |
| **Embedding** | FastEmbed (ONNX) | 12x faster than PyTorch, no Torch dependency |
| **Embedding Model** | all-MiniLM-L6-v2 | 22M params, 384-dim, fastest quality option |
| **Reranker** | FlashRank | 4 MB model, zero dependencies, CPU-native |
| **Vector Store** | sqlite-vec | Single-file, zero-infrastructure, portable |
| **Full-Text Search** | SQLite FTS5 | Built into SQLite, BM25 scoring |
| **Document Store** | SQLite | All metadata, chunks, fragments in one DB |
| **PDF Parser** | PyMuPDF (fitz) | Fastest, lowest memory, table extraction |
| **DOCX Parser** | python-docx | Lightweight, reliable |
| **API Layer** | FastAPI | Lightweight, async, high-performance |
| **Frontend** | Gradio or Streamlit | Rapid UI for local deployment |

### Dependency Footprint
```
Total install size (without model): ~200 MB
Model file:                         ~1.9 GB
Embedding model (ONNX):             ~25 MB
Reranker model:                     ~4 MB
─────────────────────────────────────────────
Total on-disk:                      ~2.2 GB
```

### What We DON'T Use (and Why)
- **No PyTorch** — replaced by ONNX Runtime (saves ~2 GB install, faster inference)
- **No ChromaDB/Milvus/Weaviate** — replaced by sqlite-vec (zero infrastructure)
- **No LangChain** — too heavy, too many dependencies, we build a lean custom pipeline
- **No LlamaIndex** — unnecessary abstraction for our focused use case
- **No Docker** — direct Python installation for minimal overhead
- **No Elasticsearch** — SQLite FTS5 provides BM25 without a JVM

---

## 12. Risk Analysis & Mitigations

### Risk 1: 3-Second Latency Not Achievable
**Probability:** Medium (for generative queries)
**Impact:** High
**Mitigation:**
- Pre-computed fragments reduce token generation by 3-5x
- Prompt caching eliminates repeated system prompt processing
- Adaptive routing bypasses LLM for 40-60% of queries
- If still too slow: switch to Qwen3-1.7B (40% faster, slight accuracy trade)
- Nuclear option: BitNet b1.58-2B (2-6x faster, experimental)

### Risk 2: Answer Quality Too Low with 3B Model
**Probability:** Low-Medium
**Impact:** Medium
**Mitigation:**
- Pre-computed fragments act as a "knowledge distillation" — heavy lifting done at indexing
- Structured prompts with few-shot examples improve small model output
- Cross-encoder reranking ensures the right chunks are selected
- Hybrid retrieval (BM25 + dense) catches both semantic and lexical matches
- If needed: upgrade to Phi-4-mini 3.8B (better quality, slightly slower)

### Risk 3: 1000-Page Document Overwhelms Memory During Indexing
**Probability:** Low
**Impact:** Low
**Mitigation:**
- Streaming page-by-page processing (never load full document)
- Batch embedding (32 chunks at a time, flush to disk)
- Indexing is a one-time offline process, can be slow

### Risk 4: SmolLM3-3B Not Available in GGUF Format
**Probability:** Very Low (HuggingFace models get GGUF quickly)
**Impact:** Medium
**Mitigation:**
- Convert with llama.cpp's `convert_hf_to_gguf.py`
- Fallback: Qwen2.5-3B-Instruct (widely available in GGUF)
- Fallback: Phi-4-mini (Microsoft provides GGUF)

### Risk 5: sqlite-vec Performance Degrades at Scale
**Probability:** Low (brute-force is fine under 100K vectors)
**Impact:** Medium
**Mitigation:**
- Partition vectors by document (search within relevant docs first)
- Two-stage retrieval: document-level → chunk-level
- For >100K chunks: switch to FAISS IVF-Flat (still CPU-friendly)

---

## 13. Sources

### Models & Inference
- [Top 5 Best LLM Models for CPU (2025)](https://www.kolosal.ai/blog-detail/top-5-best-llm-models-to-run-locally-in-cpu-2025-edition)
- [Best Open-Source SLMs 2026 (BentoML)](https://www.bentoml.com/blog/the-best-open-source-small-language-models)
- [SmolLM3 Official Site](https://smollm3.com/)
- [SmolLM3 on HuggingFace](https://huggingface.co/HuggingFaceTB/SmolLM3-3B)
- [BitNet b1.58-2B-4T on HuggingFace](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T)
- [BitNet Official Framework (GitHub)](https://github.com/microsoft/BitNet)
- [Small Language Models Guide 2026](https://localaimaster.com/blog/small-language-models-guide-2026)
- [Qwen3 and Gemma3 on Consumer Hardware](https://boredconsultant.com/2025/06/26/Qwen3-and-Gemma3-Performance-on-Consumer-Hardware/)
- [Top 15 Small Language Models (DataCamp)](https://www.datacamp.com/blog/top-small-language-models)

### RAG Architecture
- [Beyond Vector Databases: RAG Without Embeddings (DigitalOcean)](https://www.digitalocean.com/community/tutorials/beyond-vector-databases-rag-without-embeddings)
- [Building Production RAG 2026](https://brlikhon.engineer/blog/building-production-rag-systems-in-2026-complete-architecture-guide)
- [10 Types of RAG Architectures 2026](https://newsletter.rakeshgohel.com/p/10-types-of-rag-architectures-and-their-use-cases-in-2026)
- [6 Data Predictions for 2026 (VentureBeat)](https://venturebeat.com/data/six-data-shifts-that-will-shape-enterprise-ai-in-2026)

### Retrieval & Embeddings
- [FastEmbed (Qdrant)](https://github.com/qdrant/fastembed)
- [FlashRank (GitHub)](https://github.com/PrithivirajDamodaran/FlashRank)
- [sqlite-vec Stable Release](https://alexgarcia.xyz/blog/2024/sqlite-vec-stable-release/index.html)
- [State of Vector Search in SQLite](https://marcobambini.substack.com/p/the-state-of-vector-search-in-sqlite)
- [FastEmbed ONNX Lightweight Inference](https://johal.in/fastembed-onnx-lightweight-embedding-inference-2025/)

### SSMs & Alternative Architectures
- [Mamba-2 vs Griffin vs RWKV-6 Benchmark](https://dev.to/tildalice/mamba-2-vs-griffin-vs-rwkv-6-ssm-architecture-benchmark-363m)
- [2024 Post-Transformer Architectures (Latent Space)](https://www.latent.space/p/2024-post-transformers)
- [2025 Open Models Year in Review](https://www.interconnects.ai/p/2025-open-models-year-in-review)

### Inference Optimization
- [llama.cpp (GitHub)](https://github.com/ggml-org/llama.cpp)
- [llama.cpp CPU Performance](https://johannesgaessler.github.io/llamacpp_performance)
- [BitNet Can Your Mini PC Run AI](https://www.starryhope.com/ai/bitnet-1-bit-llms-mini-pc-cpu-inference/)
- [LLaMA Goes Faster on CPUs](https://justine.lol/matmul/)

---

## Next Steps

1. **Prototype Phase 1 (Week 1-2):** Set up basic retrieval pipeline
   (SQLite FTS5 + sqlite-vec + FastEmbed + FlashRank)
2. **Prototype Phase 2 (Week 2-3):** Integrate SmolLM3-3B via llama-cpp-python,
   implement prompt caching
3. **Prototype Phase 3 (Week 3-4):** Implement FARS (pre-computed fragments),
   adaptive query routing
4. **Benchmarking (Week 4-5):** Measure end-to-end latency on target hardware,
   accuracy evaluation on test documents
5. **Optimization (Week 5-6):** Profile bottlenecks, tune parameters,
   evaluate model alternatives if needed

---

*This document represents a synthesis of research across the 2025-2026 AI landscape,
filtered through the lens of constrained hardware deployment. The OpenRAG FARS architecture
is a novel approach designed specifically for this problem space — no existing framework
provides this combination of pre-computed fragments, three-tier retrieval, and adaptive routing.*
