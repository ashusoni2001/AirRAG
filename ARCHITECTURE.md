# OpenRAG — Architecture Document

## What Is OpenRAG?

OpenRAG is a **multi-document Retrieval-Augmented Generation (RAG) system** designed to run on severely constrained hardware — no GPU, 8GB RAM, Intel i5 8th Gen (or Raspberry Pi), completely air-gapped (no internet at runtime).

You feed it PDFs and DOCX files. You ask it questions. It finds the relevant passages and uses a local LLM to generate an answer — all on your machine, fully offline, in under 3 seconds.

### The Problem It Solves

Most RAG systems assume cloud GPUs, 32GB+ RAM, and API access to large language models. OpenRAG assumes none of that. It's built for environments where:

- The hardware is a low-end laptop or embedded device
- There is no network connection (classified/air-gapped environments)
- Documents are sensitive and cannot leave the machine
- Response latency must be under 3 seconds

### Key Constraints

| Constraint | Target |
|------------|--------|
| GPU | None (CPU-only inference) |
| RAM | 8 GB total (system + all models + all data) |
| CPU | Intel i5 8th Gen (4 cores, 8 threads) |
| Latency | < 10 seconds per query (strict ceiling) |
| Network | None at runtime (fully air-gapped) |
| Documents | 50+ documents, up to 1000 pages each |
| LLM requirement | Every query goes through the LLM — no shortcuts |

---

## System Overview

OpenRAG has two modes of operation:

### 1. Ingest (Offline, One-Time Per Document)

```
PDF / DOCX file
       |
       v
  [ Parser ]  ------>  Reads page by page (pdfplumber / python-docx)
       |                Flushes each page from memory after reading
       v                (handles 1000-page PDFs in < 50 MB RAM)
  [ Chunker ] ------>  Splits text into 512-char overlapping pieces
       |                Snaps to sentence boundaries
       v
  [ Embedder ] ----->  Converts each chunk to a 384-dim vector
       |                Uses bge-small-en-v1.5 (ONNX, ~50 MB)
       v
  [ Store ]   ------>  Saves everything into a single SQLite database:
                        - chunks table (raw text)
                        - chunks_fts (BM25 full-text search index)
                        - vec_chunks (dense vector index via sqlite-vec)
```

**Result:** One `.db` file contains the entire searchable knowledge base. No external services. Copy the file to deploy.

### 2. Query (Online, Every User Question)

```
User: "Where does Jane work as a governess?"
       |
       v
  [ Embed Query ] ---------->  Turn question into a 384-dim vector (~50 ms)
       |
       v
  [ Cache Lookup ] --------->  "Have we seen this question before?" (< 1 ms)
       |                        If yes: return cached answer instantly
       |                        If no: continue...
       v
  [ Query Expansion ] ------->  LLM generates 3 alternative search queries (~1s)
       |                         "governess position Jane Eyre Thornfield"
       |                         "Jane employment Rochester estate"
       |                         "where did Jane work after leaving Lowood"
       v
  [ Retrieve x4 ] ----------->  For EACH query variant (original + 3 expanded):
       |                         - BM25 keyword search (FTS5, OR mode) -> top 100
       |                         - Dense vector search (sqlite-vec)    -> top 100
       |                         - RRF fusion per variant
       |                        Then RRF fusion ACROSS all variants -> top 30
       |                        (~200-400 ms total)
       v
  [ Rerank ] ----------------->  FlashRank MiniLM-L-12 cross-encoder re-scores
       |                         top 30 candidates, picks best 5 chunks
       |                         (~1.5-2s)
       v
  [ Neighbor Expansion ] ---->  For each of the 5 chunks, fetch 1 chunk
       |                        before and after from the same document (~50 ms)
       |                        Deduplicates overlapping neighbors
       v
  [ Build Context ] ---------->  Concatenates expanded chunks into context block
       |                         (< 1 ms)
       v
  [ LLM Generate ] ----------->  Sends to local LLM via chat API:
       |                           System: "Answer based on the context..."
       |                           User: "Context: {chunks}\n\nQuestion: {question}"
       |                         Model generates answer
       v
  [ Cache Store ] ------------->  Save answer for future similar questions
       |
       v
  QueryResult {
      answer: "Jane works as a governess at Thornfield Hall.",
      chunks: [5 source chunks with neighbors],
      timings: {embed: 50ms, query_expand: 1000ms, retrieve: 300ms,
                rerank: 1900ms, neighbors: 50ms, llm: 1500ms},
      token_usage: {prompt: 5400, completion: 24}
  }
```

---

## Technology Stack

Every dependency was chosen for a reason. No bloat.

| Component | Technology | Why This One |
|-----------|-----------|-------------|
| LLM inference | llama-cpp-python 0.3.16 | Runs any GGUF model on CPU. No PyTorch. |
| LLM model | Llama-3.2-3B-Instruct Q4_K_M | Best balance of quality and size for RAG. |
| Embeddings | FastEmbed + bge-small-en-v1.5 | ONNX, 50 MB, 384 dims. No PyTorch. |
| Reranking | FlashRank + MiniLM-L-12 (~34 MB) | 12-layer cross-encoder. Major upgrade from TinyBERT. |
| Query expansion | Built-in (LLM prompt) | 3 query variants per question. Zero extra deps. |
| Chunking | semchunk | Sentence-boundary-aware. Zero deps. 1 MB. |
| BM25 search | SQLite FTS5 (OR mode) | Built into SQLite. Stop word filtering. |
| Vector search | sqlite-vec | SQLite extension. Single file. No ChromaDB. |
| PDF parsing | pdfplumber + chapter detection | MIT license. Font-size heuristics for structure. |
| DOCX parsing | python-docx | Lightweight. No LibreOffice dependency. |
| Config | TOML (stdlib tomllib) | No extra dependency. Python-native. |

**What we deliberately avoid:** PyTorch, LangChain, ChromaDB, Docker, any cloud service, any dependency that adds hundreds of MB.

---

## Project Structure

```
OpenRAG/
├── openrag.toml                     # Configuration (change model here)
├── ARCHITECTURE.md                  # This document
├── PROJECT_PROGRESS.md              # Phase tracking
├── RESEARCH_REPORT.md               # V1 research (FARS approach)
├── RESEARCH_REPORT_V2.md            # V2 research (extractive QA)
├── RESEARCH_REPORT_V3.md            # V3 research (current LLM-driven)
│
├── src/openrag/                     # Production code (Phase 2)
│   ├── __init__.py                  # Package version
│   ├── types.py                     # Data types: Chunk, QueryResult, Document
│   ├── config.py                    # TOML config loading + validation
│   ├── store.py                     # SQLite: chunks, FTS5, vectors, cache
│   ├── pipeline.py                  # Main orchestrator: ingest() and query()
│   │
│   ├── ingest/                      # Document ingestion
│   │   ├── parser.py                # PDF/DOCX → pages (lazy iterator)
│   │   └── chunker.py               # Pages → overlapping text chunks
│   │
│   ├── index/                       # Indexing
│   │   ├── embedder.py              # Embedder protocol + FastEmbed impl
│   │   ├── indexer.py               # Orchestrator: parse → chunk → embed → store
│   │   └── context_enricher.py      # Contextual retrieval (LLM-based, optional)
│   │
│   ├── retrieve/                    # Retrieval
│   │   ├── retriever.py             # Retriever protocol + Hybrid BM25+Dense+RRF
│   │   ├── reranker.py              # Reranker protocol + FlashRank impl
│   │   └── query_expander.py        # Multi-query expansion (LLM-based)
│   │
│   └── generate/                    # LLM generation
│       ├── llm.py                   # LLM protocol + llama-cpp-python impl + TurboRAG warmup
│       ├── context.py               # Context building strategies (full, key_sentences, focused)
│       ├── cache.py                 # Semantic cache (SQLiteSemanticCache — enabled in Phase 3)
│       └── kv_store.py              # KV-cache file storage for TurboRAG (Phase 3)
│
├── experiments/                     # Phase 1 experiment scripts
│   ├── common.py                    # Shared utilities
│   ├── exp01_model_benchmark.py     # Model speed/quality benchmarks
│   ├── exp02_embedding_retrieval.py # Embedding + retrieval tests
│   ├── exp03_reranking.py           # FlashRank validation
│   ├── exp04_end_to_end.py          # Full pipeline latency breakdown
│   ├── exp05_context_strategy.py    # Context building comparison
│   ├── exp06_answer_quality.py      # Answer quality (Claude CLI judge)
│   ├── interactive_ui.py            # Gradio manual testing UI
│   └── results/                     # JSON result files
│
├── models/                          # GGUF model files
│   ├── gemma-3-1b-it-Q4_K_M.gguf   # Current model (769 MB)
│   ├── Qwen3-1.7B-Q4_K_M.gguf      # Alternative (1.1 GB)
│   └── Pleias-RAG-1B-Q4_K_M.gguf   # Alternative (711 MB)
│
├── Testing-Data/                    # Evaluation data
│   ├── jane-eyre-charlotte-bronte.pdf
│   └── QnA.txt                      # 20 Q&A pairs for testing
│
└── data/                            # Runtime databases
    └── openrag.db                   # Production database
```

**Total production code: ~1,300 lines across 18 files.**

---

## Design Decisions

### 1. Python Protocols, Not Abstract Base Classes

Every swappable component (LLM, Embedder, Retriever, Reranker, Cache) is defined as a **Protocol** (PEP 544):

```python
class LLM(Protocol):
    def generate(self, messages: list[dict[str, str]], max_tokens: int = 40) -> LLMResponse: ...
    def unload(self) -> None: ...
```

Any class with `generate()` and `unload()` methods automatically satisfies this contract. No inheritance required. No `super().__init__()`. No framework lock-in.

**Why not ABCs?** ABCs force explicit inheritance (`class MyLLM(ABC)`). Protocols are structural — if it walks like a duck, it's a duck. This is more Pythonic and makes it trivial to wrap third-party libraries without subclassing.

### 2. Single SQLite Database

Everything lives in one `.db` file:
- `documents` — metadata (filename, page count)
- `chunks` — raw text chunks with source tracking
- `chunks_fts` — FTS5 full-text search index (BM25)
- `vec_chunks` — sqlite-vec vector index (dense retrieval)
- `cache` — semantic query-response cache

**Why?** One file to deploy, back up, and manage on air-gapped hardware. SQLite handles concurrent reads, transactions, and data integrity. No Redis, no Postgres, no external service.

### 3. TOML Configuration

All tunables live in `openrag.toml`. Changing models, thread counts, context sizes, or enabling/disabling features requires zero code changes:

```toml
[llm]
model_path = "models/gemma-3-1b-it-Q4_K_M.gguf"
n_threads = 4
n_gpu_layers = 0       # 0 = CPU only, -1 = use GPU
max_gen_tokens = 40

[cache]
enabled = false         # flip to true when Phase 3 is ready
```

**Why TOML over YAML?** Python 3.11+ includes `tomllib` in the standard library. Zero extra dependencies. YAML requires installing PyYAML.

### 4. Dependency Injection on Pipeline

The `Pipeline` class accepts optional overrides for every component:

```python
# Default: everything created from config
pipeline = Pipeline(config)

# Custom: inject your own LLM backend
pipeline = Pipeline(config, llm=MyCustomLLM())

# Testing: mock the LLM, use a fake store
pipeline = Pipeline(config, llm=MockLLM(), embedder=MockEmbedder())
```

This means you can swap any component without touching Pipeline code. Future backends (ONNX Runtime, vLLM, API-based models) plug in the same way.

### 5. Hybrid Retrieval with RRF Fusion

Two retrieval methods run in parallel and their results are merged:

- **BM25 (FTS5):** Exact keyword matching. Catches entity names, codes, specific terms.
- **Dense (sqlite-vec):** Semantic similarity. Catches paraphrases, related concepts.
- **RRF fusion:** `score(doc) = sum(1 / (60 + rank + 1))` — parameter-free merging.

This consistently outperforms either method alone by 15-25% on retrieval accuracy.

---

## How to Swap Models

### Change the GGUF model

1. Download a new GGUF model into `models/`
2. Edit `openrag.toml`:
   ```toml
   [llm]
   model_path = "models/new-model-Q4_K_M.gguf"
   ```
3. Run. Done.

The chat completion API (`create_chat_completion`) handles model-specific prompt templates automatically. No prompt format code to change.

### Use GPU instead of CPU

```toml
[llm]
n_gpu_layers = -1   # offload all layers to GPU
```

### Change the embedding model

```toml
[embedder]
model_name = "BAAI/bge-base-en-v1.5"   # larger, more accurate
```

Note: changing the embedding model requires re-indexing all documents (the vector dimensions change).

### Use a completely different LLM backend

Write a class with `generate()` and `unload()` methods:

```python
class MyAPIBasedLLM:
    def generate(self, messages, max_tokens=40):
        # Call your API, return LLMResponse
        ...
    def unload(self):
        pass

pipeline = Pipeline(config, llm=MyAPIBasedLLM())
```

---

## Usage

### Basic Usage

```python
from openrag.config import OpenRAGConfig
from openrag.pipeline import Pipeline

config = OpenRAGConfig.from_toml("openrag.toml")

with Pipeline(config) as p:
    # Index documents (one-time)
    p.ingest("path/to/document.pdf")
    p.ingest("path/to/another.docx")

    # Query
    result = p.query("What is the company's revenue?")
    print(result.answer)
    print(result.timings)
```

### Index a directory

```python
with Pipeline(config) as p:
    docs = p.ingest_directory("path/to/documents/")
    print(f"Indexed {len(docs)} documents")
```

---

## Current Performance

### Phase 4: After Retrieval Upgrades (Dev Machine, GPU)

**Model:** Llama-3.2-3B-Instruct-Q4_K_M, n_ctx=8192, GPU layers=-1

| Component | Time | Notes |
|-----------|------|-------|
| Query embedding | ~50 ms | FastEmbed bge-small-en-v1.5 |
| Cache lookup | < 1 ms | Model-scoped semantic cache |
| **Query expansion** | **~1,000 ms** | **LLM generates 3 query variants** |
| Retrieve (x4 variants) | ~200-400 ms | BM25 + Dense + RRF per variant |
| **Reranking** | **~1,900 ms** | **MiniLM-L-12 on 30 candidates** |
| Neighbor expansion | ~50 ms | DB query for adjacent chunks |
| Context building | < 1 ms | Full chunks concatenation |
| LLM generation | ~1,500 ms | Llama 3.2 3B on GPU |
| **Total** | **~4,700-7,400 ms** | GPU speeds, not representative |

### Quality Metrics (Phase 4)

| Metric | Before Upgrades | After Upgrades |
|--------|----------------|----------------|
| Answer rate (20 Q&A) | 5% (1/20) | **85% (17/20)** |
| Not found failures | 19/20 | 3/20 |
| Avg query time (GPU) | ~1.5s | ~7.4s |

### Phase 2 Baseline (no acceleration, for reference)

| Component | Time | Status |
|-----------|------|--------|
| Query embedding | 80-230 ms | Done |
| BM25 + Dense retrieval | 13-150 ms | Done |
| FlashRank reranking | 50-250 ms | Done |
| Context building | < 1 ms | Done |
| **LLM generation** | **8,500-18,000 ms** | **Bottleneck** |
| **Total** | **~9,000-18,000 ms** | **Over budget** |

### Constrained Benchmark (4 threads, no LlamaRAMCache, CUDA build with n_gpu_layers=0)

**Hardware simulation:** i5 8th Gen (4 threads), 8GB RAM budget. Run on i9 14th Gen — numbers are optimistic lower bounds (i9 is faster per-thread). CUDA build adds ~20-30% overhead vs pure CPU build.

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| Avg query latency (cache miss) | 6,645 ms | < 10,000 ms | **PASS** |
| Avg LLM decode time | 6,324 ms | — | 95% of latency |
| Cache hit latency | < 1 ms | < 10,000 ms | **PASS** |
| Cache hit rate (retest) | 20/20 (100%) | 100% | **PASS** |
| Memory after load | 632 MB | < 6,144 MB | **PASS** |
| Memory peak (20 queries) | 5,155 MB | < 6,144 MB | **PASS** |
| Latency pass rate | 19/20 | all < 10s | 1 outlier at 15.4s |

**Key findings:**
1. LLM decode is 95% of total latency — retrieval+reranking (~300ms) is not the problem
2. Memory is flat at ~5.1 GB across all queries — no leaks
3. Semantic cache works perfectly — 100% hit rate on repeated queries, <1ms response
4. `full_chunks` context preserves answer quality (only 2/20 "I don't know")
5. LlamaRAMCache was DISABLED — each cached state is ~500MB, would blow 8GB budget instantly

**Lesson learned:** LlamaRAMCache stores full KV-cache dumps (~500MB per state for a 1B model). On constrained hardware this is unusable. Built-in prefix matching (separate from the cache) still provides system prompt reuse between consecutive calls.

---

## Development Phases

| Phase | What | Status |
|-------|------|--------|
| **Phase 1** | Experiments — benchmark models, embeddings, retrieval, reranking | **Complete** |
| **Phase 2** | Core pipeline — model-agnostic, config-driven, production code | **Complete** |
| **Phase 3** | Acceleration — semantic caching, memory optimization, constrained testing | **Complete** |
| **Phase 4** | Retrieval quality — multi-query, reranker upgrade, structure extraction, eval | **In Progress (85%)** |
| **Phase 5** | Packaging — air-gapped Windows/edge deployment | Planned |

### Phase 3: How We Hit the 3-Second Target

The raw LLM speed (~4 t/s) cannot generate 40 tokens in 3 seconds. Phase 3 attacks this with three architectural innovations:

**Semantic Caching:** If a user asks a question similar to one we've already answered (cosine similarity > 0.92), return the cached answer in ~5 ms. In domain-specific use (legal docs, policies, FAQs), 60-80% of queries hit the cache in steady state. Average latency drops to ~400-600 ms.

**TurboRAG (KV-Cache Pre-computation):** At index time, run each chunk through the LLM once and save the internal state (KV-cache) to disk. At query time, load these pre-computed states instead of re-reading the context. Eliminates ~2-3 seconds of prefill time per query.

**FARS (Fragment-Augmented Response Synthesis):** At index time, extract key facts and potential Q&A pairs from each chunk using the LLM (offline, speed doesn't matter). At query time, for simple factual questions, select the best pre-computed fragment — the LLM only verifies or lightly edits instead of generating from scratch.

None of these require changing the pipeline architecture. The Protocol-based design means each optimization plugs into the existing `SemanticCache`, `ContextBuilder`, or `LLM` interfaces.

---

## Architecture Iteration History

This project went through three research iterations before arriving at the current architecture:

- **V1 (FARS):** Pre-compute answer fragments at index time, route queries to fragments or LLM. Rejected — LLM hallucinated during fragment generation, creating a garbage-in-garbage-out loop.

- **V2 (Extractive QA):** Use a BERT-based span extractor for 45-55% of queries, LLM for the rest. Rejected — extractive QA is trivially simple (`model.predict(q, ctx) → span`), not a novel architecture.

- **V3 (LLM-Driven + TurboRAG):** Every query goes through the LLM. Acceleration via KV-cache pre-computation, semantic caching, and focused context extraction. **This is the current architecture.**

The research reports (`RESEARCH_REPORT.md`, `RESEARCH_REPORT_V2.md`, `RESEARCH_REPORT_V3.md`) contain the full analysis for each iteration.

---

## Novelty Assessment — Brutal Honesty

*Researched March 2026. Every claim verified against production systems and published work.*

### What Is NOT Novel

Every individual component in OpenRAG exists in other systems:

| Component | Who Already Does It | Reference |
|-----------|-------------------|-----------|
| Multi-query + RRF fusion | LlamaIndex `QueryFusionRetriever` — identical architecture | [docs.llamaindex.ai](https://docs.llamaindex.ai/en/stable/examples/retrievers/reciprocal_rerank_fusion/) |
| SQLite-only RAG (FTS5 + sqlite-vec) | sqlite-vec creator published this exact pattern | [alexgarcia.xyz/blog/2024/sqlite-vec-hybrid-search](https://alexgarcia.xyz/blog/2024/sqlite-vec-hybrid-search/index.html) |
| Zero-framework (no LangChain/PyTorch) | Common production choice, dozens of implementations | GPT4All LocalDocs, countless blog tutorials |
| Boilerplate page filtering | Standard preprocessing | Azure RAG guidance, Unstructured.io, Vertex AI |
| Model-scoped semantic cache | GPTCache does it by default — basic correctness | [gptcache.readthedocs.io](https://gptcache.readthedocs.io/en/latest/configure_it.html) |
| Neighbor chunk expansion | Multiple named implementations | LlamaIndex SentenceWindowNodeParser, Elasticsearch, LanceDB, Verba |

**Verdict:** OpenRAG is a competent integration of well-known RAG techniques. "Combining known techniques" is engineering, not novelty.

### What IS Potentially Novel

**1. Full hybrid pipeline on genuine 8GB/no-GPU edge hardware (UNPROVEN)**

Most edge RAG systems compromise: they drop the reranker, go vector-only, or skip the LLM entirely. OpenRAG attempts to keep the *full* pipeline — hybrid BM25+Dense retrieval, cross-encoder reranking (MiniLM-L-12), multi-query expansion, AND LLM generation — all within 8GB RAM on CPU-only hardware.

If this can be **demonstrated with published benchmarks** on real target hardware (i5 8th Gen, 8GB RAM, no GPU), that would be a legitimate contribution. Not because the architecture is novel, but because the engineering constraints are genuinely hard.

**Current status:** UNPROVEN. All testing so far on RTX 4070 dev machine. Must validate on real hardware.

**2. TurboRAG KV-cache pre-computation for edge devices (PLANNED, NOT BUILT)**

From the V3 research report (EMNLP 2025 paper). Pre-compute KV states per chunk at index time, load at query time to skip prefill. This eliminates ~2-3s of context encoding on CPU. No existing edge RAG system implements this. The research paper targets server GPUs, not 8GB edge devices.

**Current status:** Researched and designed, not implemented. This is the single most novel idea in the project.

### What Would Make OpenRAG Publishable

| Direction | Novelty Level | Difficulty | Status |
|-----------|--------------|------------|--------|
| Quantified edge deployment profiles — exact memory breakdowns and latency waterfalls on real 8GB hardware | **High** (no one publishes these) | Low (just measurement) | TODO |
| TurboRAG KV-cache pre-computation on edge | **High** (novel for edge) | High (llama.cpp KV manipulation) | Designed only |
| Adaptive retrieval complexity — auto-downgrade from hybrid+rerank to vector-only under latency pressure | **High** (no published work) | Medium | Not started |
| Memory-mapped GGUF + retrieval co-scheduling to avoid thrashing on 8GB | **High** (no published work) | High | Not started |
| Incremental index updates without full re-embedding | **Medium** (some work exists) | Medium | Not started |

### The MVP Path

The most achievable path to a genuinely novel MVP:

1. **Prove it works on real hardware** — Run the full pipeline on i5 8th Gen / 8GB / no GPU. Publish the exact numbers: memory per component, latency per stage, quality scores. If it works within constraints, that alone is publishable.

2. **Implement TurboRAG** — Pre-compute KV-caches per chunk at index time. This is the one idea from the research that no edge system has implemented. Combined with #1, this would be a strong paper.

3. **Add adaptive complexity** — If latency budget is tight, skip query expansion. If memory is tight, use lighter reranker. No system does this intelligently today.

The order matters: #1 is achievable tomorrow, #2 is the real differentiator, #3 is the polish.
