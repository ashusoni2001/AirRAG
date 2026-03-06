# OpenRAG — Architecture Document

## What Is OpenRAG?

OpenRAG is a **multi-document Retrieval-Augmented Generation (RAG) system** designed to run on severely constrained hardware — no GPU, 8GB RAM, Intel i5 8th Gen (or Raspberry Pi), completely air-gapped (no internet at runtime).

You feed it PDFs and DOCX files. You ask it questions. It finds the relevant passages and uses a local LLM to generate an answer — all on your machine, fully offline.

### The Problem It Solves

Most RAG systems assume cloud GPUs, 32GB+ RAM, and API access to large language models. OpenRAG assumes none of that. It's built for environments where:

- The hardware is a low-end laptop or embedded device
- There is no network connection (classified/air-gapped environments)
- Documents are sensitive and cannot leave the machine
- The system must work out of the box after a one-time setup

### Key Constraints

| Constraint | Target |
|------------|--------|
| GPU | None (CPU-only inference) |
| RAM | 8 GB total (system + all models + all data) |
| CPU | Intel i5 8th Gen (4 cores, 8 threads) |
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
       |                Detects chapters via font-size heuristics + regex
       |                Flushes each page from memory after reading
       v                (handles 1000-page PDFs in < 50 MB RAM)
  [ Chunker ] ------>  semchunk: sentence-boundary-aware splitting
       |                1500 chars per chunk, 300 char overlap
       |                Prefixes each chunk with [Page X | Chapter Y]
       |                Filters out synopsis/TOC boilerplate pages
       v
  [ Embedder ] ----->  Converts each chunk to a 384-dim vector
       |                Uses bge-small-en-v1.5 (ONNX, ~50 MB)
       v
  [ Store ]   ------>  Saves everything into a single SQLite database:
                        - documents table (metadata)
                        - chunks table (raw text + page/chapter info)
                        - chunks_fts (BM25 full-text search via FTS5)
                        - vec_chunks (dense vector index via sqlite-vec)
```

**Result:** One `.db` file contains the entire searchable knowledge base. No external services. Copy the file to deploy.

### 2. Query (Online, Every User Question)

```
User: "Where does Jane work as a governess?"
       |
       v
  [ Embed Query ] ---------->  Turn question into a 384-dim vector (~85 ms)
       |
       v
  [ Cache Lookup ] --------->  "Have we seen this question before?" (< 1 ms)
       |                        Cosine similarity > 0.92 = cache hit
       |                        If yes: return cached answer instantly
       |                        If no: continue...
       v
  [ Query Expansion ] ------->  KeywordQueryExpander: morphological stemming
       |                         "governess" -> "govern", "work" -> "work"
       |                         Generates 1 keyword variant (< 1 ms)
       |                         (LLM expansion available as fallback)
       v
  [ Retrieve x2 ] ----------->  For EACH query variant (original + stemmed):
       |                         - BM25 keyword search (FTS5, OR mode) -> top 50
       |                         - Dense vector search (sqlite-vec)    -> top 50
       |                         - RRF fusion per variant
       |                        Then RRF fusion ACROSS variants -> top 15
       |                        (~130-170 ms)
       v
  [ Rerank ] ----------------->  FlashRank TinyBERT-L-2 cross-encoder re-scores
       |                         15 candidates, picks best 3 chunks
       |                         (~225 ms)
       v
  [ Build Context ] ---------->  Token-budget-aware concatenation:
       |                         Budget = (n_ctx - 300 - max_gen_tokens) * 3 chars/tok
       |                         Adds chunks greedily in rerank order until budget
       |                         (< 1 ms)
       v
  [ LLM Generate ] ----------->  Streams tokens to UI via chat API:
       |                           System: "Answer using ONLY the context..."
       |                           User: "Context: {chunks}\n\nQuestion: {question}"
       |                         Tokens stream as generated — TTFT ~2s on CPU
       v
  [ Cache Store ] ------------->  Save answer for future similar questions
       |
       v
  QueryResult {
      answer: "Jane works as a governess at Thornfield Hall.",
      chunks: [3 source chunks],
      timings: {embed: 85ms, expand: 1ms, retrieve: 130ms,
                rerank: 225ms, llm: 596ms},
      token_usage: {prompt: 1400, completion: 25}
  }
```

---

## Technology Stack

Every dependency was chosen for a reason. No bloat.

| Component | Technology | Why This One |
|-----------|-----------|-------------|
| LLM inference | llama-cpp-python 0.3.16 | Runs any GGUF model on CPU. No PyTorch. |
| LLM model | Llama-3.2-3B-Instruct Q4_K_M (recommended) | Best quality for RAG on 8GB hardware. |
| Embeddings | FastEmbed + bge-small-en-v1.5 | ONNX, 50 MB, 384 dims. No PyTorch. |
| Reranking | FlashRank + TinyBERT-L-2 (~4 MB) | 2-layer cross-encoder. 225ms on CPU. |
| Query expansion | KeywordQueryExpander (stemming) | Morphological suffix-stripping. < 1ms. Zero LLM cost. |
| Chunking | semchunk | Sentence-boundary-aware. Zero deps. 1 MB. |
| BM25 search | SQLite FTS5 (OR mode) | Built into SQLite. Stop word filtering. |
| Vector search | sqlite-vec | SQLite extension. Single file. No ChromaDB. |
| PDF parsing | pdfplumber + chapter detection | MIT license. Font-size heuristics for structure. |
| DOCX parsing | python-docx | Lightweight. No LibreOffice dependency. |
| Model downloads | huggingface_hub | Pull GGUFs from HuggingFace. One command. |
| Config | TOML (stdlib tomllib) | No extra dependency. Python-native. |
| UI | Gradio | Streaming support. Zero frontend code. |

**What we deliberately avoid:** PyTorch, LangChain, ChromaDB, Docker, any cloud service, any dependency that adds hundreds of MB.

---

## Project Structure

```
OpenRAG/
├── openrag.toml                     # All configuration (model, retrieval, chunking)
├── pyproject.toml                   # Dependencies and build config
├── ARCHITECTURE.md                  # This document
├── PROJECT_PROGRESS.md              # Phase tracking and evaluation results
├── RESEARCH_REPORT.md               # V1 research (FARS approach — rejected)
├── RESEARCH_REPORT_V2.md            # V2 research (extractive QA — rejected)
├── RESEARCH_REPORT_V3.md            # V3 research (current LLM-driven)
│
├── src/openrag/                     # Production code
│   ├── __init__.py
│   ├── types.py                     # Data types: Chunk, RetrievedChunk, QueryResult, Document
│   ├── config.py                    # TOML config -> validated dataclasses (12 config sections)
│   ├── store.py                     # SQLite: chunks, FTS5 (OR mode), sqlite-vec, cache table
│   ├── pipeline.py                  # Orchestrator: query(), query_stream(), ingest()
│   ├── models.py                    # Model registry: 7 tested GGUFs with HF download metadata
│   ├── utils.py                     # Memory monitoring, budget checks
│   │
│   ├── ingest/                      # Document ingestion
│   │   ├── parser.py                # PDF/DOCX -> pages (lazy). Chapter detection via font-size.
│   │   └── chunker.py               # semchunk splitting. Synopsis/TOC filtering. Page/chapter prefixes.
│   │
│   ├── index/                       # Indexing
│   │   ├── embedder.py              # Embedder protocol + FastEmbed impl
│   │   ├── indexer.py               # parse -> chunk -> embed -> store orchestrator
│   │   └── context_enricher.py      # Contextual retrieval: LLM-generated chunk prefixes (optional)
│   │
│   ├── retrieve/                    # Retrieval
│   │   ├── retriever.py             # Retriever protocol + HybridRetriever (BM25 + Dense + RRF)
│   │   ├── reranker.py              # Reranker protocol + FlashRank impl + NoOp fallback
│   │   └── query_expander.py        # KeywordQueryExpander (stemming) + LLM QueryExpander
│   │
│   └── generate/                    # LLM generation
│       ├── llm.py                   # LLM protocol + LlamaCppLLM (generate + generate_stream)
│       ├── context.py               # FullChunksContext (token-budget) + KeySentencesContext
│       ├── cache.py                 # SemanticCache protocol + SQLiteSemanticCache (model-scoped)
│       └── kv_store.py              # KV-cache file storage for TurboRAG (not yet active)
│
├── scripts/
│   ├── download_model.py            # Model download CLI: --list, --status, download by name
│   ├── eval_qna.py                  # 20-question evaluation: --cpu, --expand-mode, timing breakdown
│   └── enrich_chunks.py             # Standalone contextual enrichment (optional)
│
├── ui.py                            # Gradio UI with streaming response
│
├── experiments/                     # Phase 1 experiment scripts (6 experiments)
│   ├── exp01_model_benchmark.py     # Model speed/quality benchmarks
│   ├── exp02_embedding_retrieval.py # Embedding + retrieval tests
│   ├── exp03_reranking.py           # FlashRank validation
│   ├── exp04_end_to_end.py          # Full pipeline latency breakdown
│   ├── exp05_context_strategy.py    # Context building comparison
│   └── exp06_answer_quality.py      # Answer quality (Claude CLI judge)
│
├── models/                          # GGUF model files (downloaded via script)
│   ├── README.md                    # Download instructions
│   ├── Llama-3.2-3B-Instruct-Q4_K_M.gguf   # Recommended (2.0 GB)
│   ├── gemma-3-1b-it-Q4_K_M.gguf           # Fastest (769 MB)
│   ├── Qwen3-1.7B-Q4_K_M.gguf              # Alternative (1.1 GB)
│   └── ...
│
├── Testing-Data/                    # Evaluation data
│   ├── jane-eyre-charlotte-bronte.pdf
│   └── QnA.txt                      # 20 Q&A pairs (easy/medium/hard)
│
└── data/                            # Runtime databases
    └── ui.db                        # Default database (created on first run)
```

**Total production code: ~2,450 lines across 18 source files.**

---

## Design Decisions

### 1. Python Protocols, Not Abstract Base Classes

Every swappable component (LLM, Embedder, Retriever, Reranker, ContextBuilder, Cache) is defined as a **Protocol** (PEP 544):

```python
class LLM(Protocol):
    def generate(self, messages: list[dict[str, str]], max_tokens: int = 40) -> LLMResponse: ...
    def unload(self) -> None: ...
```

Any class with matching methods automatically satisfies the contract. No inheritance, no `super().__init__()`, no framework lock-in. Future backends (ONNX Runtime, vLLM, API-based) plug in without subclassing.

### 2. Single SQLite Database

Everything lives in one `.db` file:
- `documents` — metadata (filename, page count, size)
- `chunks` — raw text chunks with source/page/offset tracking
- `chunks_fts` — FTS5 full-text search index (BM25, OR mode, stop words)
- `vec_chunks` — sqlite-vec vector index (384-dim dense retrieval)
- `cache` — semantic query-response cache (model-scoped)

One file to deploy, back up, and manage. No Redis, no Postgres, no external service.

### 3. Token-Budget Context Building

The context builder enforces a hard character budget derived from the LLM's context window:

```python
reserved_tokens = 300 + max_gen_tokens  # system prompt + query + generation
available_tokens = n_ctx - reserved_tokens
max_context_chars = available_tokens * 3  # ~3 chars per token (conservative)
```

Chunks are added greedily in rerank order until the budget is reached. This prevents context overflow errors and ensures the LLM always has room to generate.

### 4. Zero-Cost Query Expansion

Instead of burning 1-2 seconds on LLM-based query expansion, the `KeywordQueryExpander` uses morphological suffix-stripping:

```
"What book was Jane reading?" -> "what book jane read"
```

This generates a keyword variant in < 1ms that bridges vocabulary mismatch (e.g., "reading" matches "read" in BM25). Tested at equal quality to LLM expansion (95% vs 95% answer rate) at 1000x lower cost.

LLM-based expansion remains available via `[query_expansion] mode = "llm"` for cases where stemming isn't sufficient.

### 5. Streaming LLM Response

The LLM generates tokens one at a time via `create_chat_completion(stream=True)`. The pipeline's `query_stream()` method yields partial `QueryResult` objects as tokens arrive. The UI updates in real-time.

On CPU, this reduces perceived latency from ~12s (blank screen) to ~2s (first token appears, answer forms progressively). Total time is unchanged, but the user experience is dramatically better.

### 6. System Prompt KV Reuse (Automatic)

llama-cpp-python's built-in prefix matching detects when consecutive calls share a common token prefix (same system prompt). KV-cache entries for the shared prefix are reused in-place — no external cache needed. This saves 50-100ms per query automatically.

### 7. Model-Scoped Semantic Cache

Cached answers are tagged with the model filename. Switching models never returns stale answers from a different model. Cache entries use cosine similarity (threshold 0.92) for fuzzy matching — "What is Jane's job?" and "Where does Jane work?" hit the same cache entry.

### 8. Dependency Injection on Pipeline

The `Pipeline` class accepts optional overrides for every component:

```python
# Default: everything created from config
pipeline = Pipeline(config)

# Custom: inject your own LLM backend
pipeline = Pipeline(config, llm=MyCustomLLM())

# Testing: mock everything
pipeline = Pipeline(config, llm=MockLLM(), embedder=MockEmbedder())
```

---

## Configuration

All tunables live in `openrag.toml`. Changing models, retrieval parameters, or enabling/disabling features requires zero code changes.

### Current Production Configuration

```toml
[hardware]
profile = "i5-8th-gen"
ram_budget_mb = 6144          # 6GB for app (8GB total - 2GB OS headroom)
max_threads = 4

[llm]
model_path = "models/gemma-3-1b-it-Q4_K_M.gguf"
n_ctx = 2048
n_threads = 4
n_gpu_layers = 0              # 0 = CPU only
max_gen_tokens = 40
temperature = 0.1

[embedder]
model_name = "BAAI/bge-small-en-v1.5"

[retriever]
bm25_top_k = 50
dense_top_k = 50
rrf_k = 60
rerank_top_k = 15             # candidates sent to reranker
final_top_k = 3               # chunks used for context

[reranker]
model_name = "ms-marco-TinyBERT-L-2-v2"
enabled = true

[chunk]
chunk_size = 1500
chunk_overlap = 300
min_chunk_length = 100

[context]
strategy = "full_chunks"      # token-budget limiter caps automatically
neighbor_window = 0           # 0 for CPU (saves tokens), 1 for GPU

[cache]
enabled = true
similarity_threshold = 0.92

[query_expansion]
enabled = true
max_variants = 2
mode = "keyword"              # "keyword" (< 1ms) or "llm" (~1000ms)
```

### How to Swap Models

```bash
# Download a model
python scripts/download_model.py llama-3.2-3b

# Edit openrag.toml
[llm]
model_path = "models/Llama-3.2-3B-Instruct-Q4_K_M.gguf"
```

The chat completion API handles model-specific prompt templates automatically. No prompt format code to change.

---

## Model Registry

Seven models tested and validated. Download via `scripts/download_model.py`:

| Name | Params | Quant | Size | Notes |
|------|--------|-------|------|-------|
| `llama-3.2-3b` | 3B | Q4_K_M | 2.0 GB | **Recommended.** Best RAG quality. |
| `llama-3.2-1b` | 1B | Q4_K_M | 776 MB | Fastest Llama. Lower quality. |
| `gemma-3-1b` | 1B | Q4_K_M | 769 MB | Good speed/quality balance. |
| `qwen3-1.7b` | 1.7B | Q4_K_M | 1.1 GB | Has thinking mode. |
| `qwen3-4b` | 4B | Q4_K_M | 2.6 GB | Tight on 8GB. |
| `pleias-rag-1b` | 1B | F16 | 2.3 GB | Purpose-built for RAG. |
| `pleias-rag-1b-q4` | 1B | Q4_K_M | 700 MB | Quantized Pleias. |

```bash
python scripts/download_model.py --list       # show all
python scripts/download_model.py --status     # show downloaded vs missing
python scripts/download_model.py llama-3.2-3b # download recommended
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

    # Query (blocking — waits for full answer)
    result = p.query("What is the company's revenue?")
    print(result.answer)
    print(result.timings)
```

### Streaming Query

```python
with Pipeline(config) as p:
    # Tokens stream as generated — ideal for UIs
    for partial in p.query_stream("Where does Jane work?"):
        print(partial.answer, end="\r", flush=True)
    # Final partial has complete timings
    print(f"\nTotal: {partial.timings['total_ms']:.0f}ms")
```

### Index a Directory

```python
with Pipeline(config) as p:
    docs = p.ingest_directory("path/to/documents/", extensions=(".pdf", ".docx"))
    print(f"Indexed {len(docs)} documents")
```

### Gradio UI

```bash
python ui.py                  # launch on http://localhost:7860
python ui.py --port 7861      # custom port
```

Features: model selection, GPU layer slider, document ingestion, streaming answers, timing breakdown, QnA browser with 20 prepared test questions.

---

## Current Performance

### Phase 4B Results (Latest)

**Test model:** gemma-3-1b-it-Q4_K_M.gguf
**Test document:** Jane Eyre (813 pages, ~600 chunks)
**Test set:** 20 Q&A pairs (easy/medium/hard)

#### GPU (Dev Machine, RTX 4070)

| Step | Time |
|------|------|
| Embed query | 84 ms |
| Query expansion (keyword) | 1 ms |
| Retrieve (BM25 + Dense + RRF) | 171 ms |
| Rerank (TinyBERT, 15 candidates) | 225 ms |
| Build context | < 1 ms |
| LLM generate | 596 ms |
| **Total** | **1,077 ms** |

**Answer rate: 95% (19/20)**

#### CPU (Dev Machine, CPU-only mode)

| Step | Time |
|------|------|
| Embed query | 142 ms |
| Query expansion (keyword) | < 1 ms |
| Retrieve | 130 ms |
| Rerank (TinyBERT) | 218 ms |
| Build context | < 1 ms |
| LLM generate | 11,416 ms |
| **Total** | **11,906 ms** |

**Answer rate: 95% (19/20)**

**Key insight:** Retrieval pipeline is fully optimized at ~490ms on CPU. The LLM prefill+decode (11.4s) is a physics bottleneck — limited by DDR4 memory bandwidth. Streaming reduces perceived latency to ~2s TTFT.

### Quality Progression

| Phase | Answer Rate | Avg Latency (GPU) |
|-------|-------------|-------------------|
| Phase 3 (baseline) | 5% (1/20) | ~1.5s |
| Phase 4A (retrieval upgrades) | 85% (17/20) | ~7.4s |
| Phase 4B (latency optimization) | **95% (19/20)** | **1.08s** |

### Memory Budget

| Component | Usage |
|-----------|-------|
| Base Python + libraries | ~150 MB |
| LLM model (gemma-3-1b Q4) | ~900 MB |
| LLM KV-cache (n_ctx=2048) | ~50 MB |
| Embedding model (bge-small) | ~130 MB |
| Reranker (TinyBERT) | ~20 MB |
| SQLite database | ~50 MB |
| Semantic cache | ~20 MB |
| **Total** | **~1,320 MB** |
| **Available (8GB - 2GB OS)** | **6,144 MB** |
| **Headroom** | **~4,800 MB** |

---

## Retrieval Architecture (Hybrid + RRF)

Two retrieval methods run and their results are merged:

1. **BM25 (FTS5):** Exact keyword matching with OR mode and stop word filtering. Catches entity names, codes, specific terms.
2. **Dense (sqlite-vec):** Semantic similarity via bge-small-en-v1.5 embeddings. Catches paraphrases, related concepts.
3. **RRF fusion:** `score(doc) = sum(1 / (k + rank + 1))` with k=60. Parameter-free merging.

With multi-query expansion, retrieval runs for each query variant (original + stemmed keywords), then a second RRF fusion merges across variants. This consistently outperforms either method alone by 15-25%.

### Why BM25 OR Mode?

SQLite FTS5 MATCH treats spaces as implicit AND — all words must appear. For RAG queries like "What book was Jane reading at the beginning?", AND mode returns zero results (no chunk contains all 8 words). OR mode with stop word filtering fixes this.

### Why TinyBERT Over MiniLM-L-12?

MiniLM-L-12 (34MB, 12 layers) scores 1.5-2s on CPU — consuming most of the latency budget. TinyBERT-L-2 (4MB, 2 layers) scores 225ms with no measurable quality loss in our eval (95% answer rate with both). The retrieval pipeline (BM25 + Dense + RRF) already provides strong ranking — the reranker only needs to fine-tune the top 15.

---

## Key Engineering Discoveries

These were learned through empirical testing, not theory:

1. **Retrieval is the bottleneck, not the LLM model.** All 1B-3B models give garbage answers if the wrong chunks are retrieved. Fixing retrieval from 5% to 95% answer rate required zero model changes.

2. **BM25 FTS5 implicit AND is a silent killer.** SQLite FTS5 MATCH treats spaces as AND by default. Multi-word queries return zero results. Must use explicit OR with stop word filtering.

3. **Synopsis/TOC pages are retrieval poison.** Generic overview pages ("This novel tells the story of Jane Eyre...") score highest BM25 for every query. Must filter during chunking.

4. **KeywordQueryExpander matches LLM expansion quality.** Simple suffix-stripping stemming ("reading" -> "read") bridges vocabulary mismatch just as well as generating 3 LLM query variants, at 1000x lower cost.

5. **final_top_k=3 beats top_k=5 or 8.** Fewer, higher-quality chunks give the LLM better signal. More chunks dilute the context with noise.

6. **n_ctx=1024 is counterproductive.** Model generates erratically with too-tight context. Latency actually increases (15s vs 12s at n_ctx=2048) as the model struggles.

7. **Contextual enrichment (LLM-generated chunk prefixes) caused term pollution.** Every chunk got "Jane Eyre" prefixed, drowning discriminating BM25 terms. Disabled by default.

8. **System prompt KV reuse is automatic.** llama-cpp-python's built-in prefix matching handles this — no explicit caching needed. Saves 50-100ms per query.

---

## Development Phases

| Phase | What | Status |
|-------|------|--------|
| **Phase 1** | Experiments — benchmark models, embeddings, retrieval, reranking | **Complete** |
| **Phase 2** | Core pipeline — model-agnostic, config-driven, production code | **Complete** |
| **Phase 3** | Semantic caching, memory optimization, constrained testing | **Complete** |
| **Phase 4A** | Retrieval quality — multi-query, structure extraction, semchunk | **Complete (85% -> 95%)** |
| **Phase 4B** | Latency optimization — keyword expansion, token budget, streaming | **Complete (7.4s -> 1.08s GPU)** |
| **Phase 5** | Air-gapped packaging (Windows/Linux) | **Planned** |

---

## Known Limitations

### Retrieval Limitations

**1. Implicit/Dialogue-Based Information**
Queries asking about information conveyed through dialogue or implication fail when the query vocabulary doesn't match the text. Example: "How did Helen Burns describe Miss Temple's character?" fails because the book conveys this through dialogue ("her language is singularly agreeable to me") — the words "describe" and "character" never appear near the relevant passage. BM25 can't match, and bge-small-en-v1.5 (33M params) can't bridge the semantic gap.

**2. Vocabulary Mismatch (Embedding Model Limitation)**
bge-small-en-v1.5 is a 33M parameter model. It cannot bridge large vocabulary gaps between query terms and document terms. "What book was Jane reading?" vs. "Bewick's History of British Birds" — the embedding model sees no connection between "book" and "Bewick's History." Multi-query expansion partially mitigates this but doesn't fully solve it.

**3. Cross-Chunk Answers**
When an answer spans a chunk boundary (e.g., a sentence starts in chunk N and ends in chunk N+1), retrieval may find only one half. `neighbor_window=1` mitigates this but is disabled on CPU to save context tokens. With `chunk_overlap=300`, most boundaries are covered, but not all.

**4. No Per-Document Retrieval Scoping**
When multiple documents are indexed, retrieval searches across all documents. A query about Jane Eyre may retrieve chunks from a machine learning textbook if terms overlap. No `doc_id` filter exists yet.

**5. Table and Structured Data**
pdfplumber extracts tables, but the chunker linearizes them into plain text. Row/column relationships are destroyed. Queries like "What was the value in row 3, column 4?" are unanswerable. Financial reports, spreadsheets, and comparison tables are poorly served.

**6. Synopsis/TOC Poisoning (Partially Fixed)**
Generic overview pages ("This novel tells the story of...") score highest for every query because they contain all important terms. The chunker filters pages matching common synopsis patterns, but unusual formats or custom TOC layouts may slip through.

### LLM Limitations

**7. CPU Latency — Physics Bottleneck**
On i5-8th-gen (DDR4-2666), LLM inference takes ~10-12s per query (1B model) due to memory bandwidth limits. Streaming reduces *perceived* latency to ~2s TTFT, but total time is unchanged. The 3-second target is mathematically impossible without TurboRAG KV-cache pre-computation or a fundamentally different inference engine.

```
Decode 40 tokens at ~20 t/s:  2,000ms
Prefill ~500 tokens at ~100 t/s: 5,000ms
Retrieval pipeline:               500ms
Total:                          ~7,500ms (best case, 1B model)
```

A 3B model (Llama 3.2 3B) doubles this to ~15-20s on CPU.

**8. Small Model Hallucination**
1B-3B class models occasionally hallucinate details not present in the context, especially for nuanced questions. The system prompt instructs "Answer using ONLY the provided context" but small models don't always follow this instruction reliably. There is no hallucination detection or guardrail.

**9. Fixed Generation Length**
`max_gen_tokens=40` forces concise answers. For questions requiring longer explanations, summaries, or multi-part answers, the output is truncated. Increasing this proportionally increases CPU latency.

**10. No Multi-Turn Conversation**
Each query is independent. There is no conversation history, coreference resolution, or follow-up question handling. "What about his wife?" after asking about Rochester will fail — the system doesn't know who "his" refers to.

### Indexing Limitations

**11. No Incremental Updates**
Modifying or deleting pages in a document requires full re-ingestion. There is no mechanism to update individual chunks or re-embed specific pages.

**12. No Document Deletion from UI**
Documents can only be deleted programmatically via `store.delete_document()`. The Gradio UI has no delete button.

**13. Contextual Enrichment Causes Term Pollution**
LLM-generated chunk prefixes (contextual retrieval) add generic terms like "Jane Eyre" to every chunk, drowning discriminating BM25 terms. Disabled by default. A potential fix: store enriched text in a separate column, use it only for dense embeddings while keeping BM25 on raw text.

**14. Single-Threaded Ingestion**
Chunking and embedding run sequentially. A 1000-page PDF takes several minutes to ingest. No parallel processing of chunks or batch embedding optimization.

### Architecture Limitations

**15. No Authentication or Multi-User Support**
The system is designed for single-user, single-machine deployment. No user accounts, access control, or audit logging.

**16. SQLite Concurrency**
SQLite supports concurrent reads but only one writer at a time. Under heavy concurrent write load (multiple simultaneous ingestions), writes will serialize. Not an issue for the target use case (single user) but limits scalability.

**17. No Format Support Beyond PDF/DOCX**
Plain text, HTML, Markdown, Excel, PowerPoint, email (.eml/.msg), and image-based documents (scanned PDFs without OCR) are not supported.

**18. Eval Set is Single-Document**
The 20-question evaluation set tests only Jane Eyre. Multi-document retrieval quality, cross-document reasoning, and domain-specific documents (legal, medical, technical) are untested.

---

## What's Not Yet Implemented

| Feature | Status | Notes |
|---------|--------|-------|
| TurboRAG KV-cache pre-computation | Researched, not built | llama.cpp lacks concatenation API. RoPE blocker. See PROJECT_PROGRESS.md Section 18. |
| ONNX Runtime GenAI | Not started | Potential 2-4x CPU speedup. Unverified. |
| Per-document retrieval scoping | Not started | Filter by doc_id when multiple docs indexed. |
| Multi-document cross-references | Not started | Phase 5+. |
| Air-gapped packaging | Not started | Embedded Python + wheels for offline deployment. |

---

## Architecture Iteration History

This project went through three research iterations before arriving at the current architecture:

- **V1 (FARS):** Pre-compute answer fragments at index time, route queries to fragments or LLM. Rejected — LLM hallucinated during fragment generation, creating a garbage-in-garbage-out loop.

- **V2 (Extractive QA):** Use a BERT-based span extractor for 45-55% of queries, LLM for the rest. Rejected — too trivial, not a novel architecture.

- **V3 (LLM-Driven):** Every query goes through the LLM. Acceleration via semantic caching, keyword query expansion, token-budget context building, and streaming response. **This is the current architecture.**

The research reports (`RESEARCH_REPORT.md`, `RESEARCH_REPORT_V2.md`, `RESEARCH_REPORT_V3.md`) contain the full analysis for each iteration.

---

## Novelty Assessment

### What Is NOT Novel

Every individual component exists in other systems:

| Component | Who Already Does It |
|-----------|-------------------|
| Multi-query + RRF fusion | LlamaIndex `QueryFusionRetriever` |
| SQLite-only RAG (FTS5 + sqlite-vec) | sqlite-vec creator published this exact pattern |
| Zero-framework (no LangChain/PyTorch) | GPT4All LocalDocs, many others |
| Model-scoped semantic cache | GPTCache does this by default |
| Neighbor chunk expansion | LlamaIndex SentenceWindowNodeParser, Elasticsearch |

**Verdict:** OpenRAG is a competent integration of well-known RAG techniques.

### What IS Potentially Novel

**1. Full hybrid pipeline on genuine 8GB/no-GPU edge hardware**

Most edge RAG systems compromise: they drop the reranker, go vector-only, or skip the LLM entirely. OpenRAG keeps the *full* pipeline — hybrid BM25+Dense retrieval, cross-encoder reranking, multi-query expansion, AND LLM generation — all within 8GB RAM on CPU-only hardware.

**Status:** Validated on dev machine in CPU-only mode (95% answer rate). Not yet tested on actual i5 8th Gen hardware.

**2. Zero-cost query expansion matching LLM quality**

Empirical proof that morphological stemming matches LLM-generated query variants for RAG retrieval (95% vs 95%), at 1000x lower latency cost. This challenges the assumption that query expansion requires an LLM.

**Status:** Validated with 20-question eval.

**3. TurboRAG on edge devices (if implemented)**

No existing edge RAG system implements KV-cache pre-computation. Would eliminate the prefill bottleneck entirely, potentially hitting the 3s CPU target.

**Status:** Researched, 5 blockers identified, not implemented.

---

*Last updated: March 2026*
*Architecture: V3 LLM-Driven with Streaming + Keyword Query Expansion*
*Eval: GPU 1.08s / CPU 11.9s / 95% answer rate (19/20)*
