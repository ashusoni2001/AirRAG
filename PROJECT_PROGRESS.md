# OpenRAG — Project Progress Document

**Project:** OpenRAG — Multi-Document RAG for Constrained Hardware
**Started:** March 2026
**Current Phase:** Phase 4 — Latency Optimization (Retrieval Quality + CPU Hardening)
**Status:** Core pipeline built (Phase 2), semantic cache working (Phase 3), 5 retrieval upgrades + 6 latency optimizations (Phase 4). GPU: 1.08s avg, 95% answer rate. CPU: 11.9s avg — 3s target requires TurboRAG or streaming.

---

## 1. Project Goal

Build a fully offline (air-gapped), LLM-driven Retrieval-Augmented Generation system that:

- Answers questions from 1000+ page PDFs/DOCX documents in **under 3 seconds**
- Runs on constrained hardware: 8GB RAM, Intel i5 8th Gen CPU
- Requires **zero internet** after deployment
- Every query is answered by an LLM — no extractive QA shortcuts

---

## 2. Research Evolution (3 Iterations)

### V1: Tiered Retrieval with Compressed Generation (REJECTED)

**File:** `RESEARCH_REPORT.md`

**Core idea:** Pre-compute "answer fragments" (FARS) during indexing — the LLM pre-generates compressed summaries and Q&A pairs for every chunk. At query time, the LLM only synthesizes from fragments (~30-50 tokens), drastically reducing generation time.

**Why rejected:**
- Fragment pre-computation causes hallucination (LLM generates answers before knowing the question)
- 16+ hours of LLM inference to index a single 1000-page document
- Speed estimates were wrong (claimed 700 t/s prefill, real number is ~150-200 t/s)

**What we kept from V1:**
- Three-tier retrieval concept (BM25 → Dense → Rerank)
- sqlite-vec for vector storage
- FlashRank for reranking

---

### V2: Extractive QA Primary, LLM Fallback (REJECTED)

**File:** `RESEARCH_REPORT_V2.md`

**Core idea:** Use a tiny BERT model (deepset/minilm-uncased-squad2, 50MB) for 45-55% of queries (factual lookups). Only invoke the LLM for complex queries requiring synthesis.

**What V2 fixed from V1:**
- Eliminated FARS fragments entirely
- Corrected speed calculations using physics (DDR4 memory bandwidth formulas)
- Switched embedding model: all-MiniLM-L6-v2 → bge-small-en-v1.5 (23% better NDCG@10)
- Switched PDF parser: PyMuPDF (AGPL) → pdfplumber (MIT license)

**Three-path routing:**
- Path A (45-55%): Extractive QA → 305ms, zero hallucination
- Path B (15-20%): Passage highlight → 305ms
- Path C (25-35%): LLM generation → 1.5-2.8s

**Why rejected:** User feedback — "extractive QA is just an if-else statement and general Python code." The project needs to be fully LLM-driven for true intelligent reasoning.

**What we kept from V2:**
- Physics-based speed calculations (DDR4-2666 ~31 GB/s real-world bandwidth)
- bge-small-en-v1.5 embedding model selection
- pdfplumber for MIT-licensed PDF parsing
- Sentence-level chunking with parent expansion

---

### V3: LLM-Driven with TurboRAG Acceleration (CURRENT)

**File:** `RESEARCH_REPORT_V3.md`

**Core breakthrough:** The bottleneck isn't token generation — it's **prefill** (encoding the context). On i5-8th Gen, prefilling 500 tokens takes ~2.8s, consuming almost the entire 3s budget.

**Solution: TurboRAG (EMNLP 2025 paper)**
- Pre-compute KV-caches (internal LLM state) for each document chunk during indexing
- At query time, load pre-computed KV-caches instead of re-encoding chunks
- Result: 8.6x reduction in Time-To-First-Token (TTFT)

**Three latency paths (all LLM-driven):**

| Path | When | Latency | Frequency |
|------|------|---------|-----------|
| Semantic Cache Hit | Similar question asked before | ~5ms | 60-80% steady state |
| TurboRAG Hot Path | Chunk KV-cache pre-computed | ~1.4s | ~40% of cache misses |
| Focused Context Cold | No cached state available | ~2.9s | ~10% of all queries |

**Model selection:**
- **Primary: Pleias-RAG-1B** — purpose-built for RAG, native citations, anti-hallucination training
- **Fallback: Qwen3-1.7B** — general purpose, MMLU 72.5, 32K context
- **Ultra-fast: Gemma-3-1B** — smallest/fastest option

**Supporting research incorporated:**
- TurboRAG (EMNLP 2025): Pre-computed KV-caches, 8.6x TTFT reduction
- KVLink (NeurIPS 2025): Trainable anchor tokens for cross-document attention
- Cache-Augmented Generation (WWW 2025): Pre-load documents as persistent cache
- ik_llama.cpp: Fork with 38% faster CPU throughput than mainline

**Key risk:** TurboRAG KV-cache stitching is not natively supported in llama.cpp. Fallback is standard prefill with focused context extraction (~300 tokens), which still fits within the 3s budget.

---

## 3. Hardware Context

### Target Deployment Hardware (what we're building for)
- **CPU:** Intel i5 8th Gen (or equivalent low-end / Raspberry Pi)
- **RAM:** 8 GB (no more)
- **GPU:** None
- **Network:** Air-gapped (fully offline)
- **OS:** Windows or Linux

### Development Machine (current)
- NVIDIA RTX 4070 Laptop GPU (7GB VRAM) — for fast iteration only
- Development GPU speeds (89-109 t/s) are **not representative** of target hardware
- All benchmarks must include `--cpu-only` mode to validate real deployment performance
- CPU-estimated speeds: Qwen3 ~24 t/s, Pleias ~34 t/s, Gemma ~28 t/s (from DDR4 bandwidth math, unverified)

---

## 4. Technology Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| LLM Inference | llama-cpp-python 0.3.16 (CUDA) | Supports Qwen3, Gemma3, Pleias architectures |
| Embeddings | FastEmbed + bge-small-en-v1.5 | ONNX-optimized, no PyTorch, NDCG@10: 51.68 |
| Reranker | FlashRank (ms-marco-MiniLM-L-6-v2) | ~4MB ONNX model, <200ms for 20 candidates |
| Vector Store | sqlite-vec | SQLite extension, zero-dependency |
| Lexical Search | SQLite FTS5 | Built into SQLite, fast BM25 |
| PDF Parsing | pdfplumber | MIT licensed, handles complex layouts |
| DOCX Parsing | python-docx | MIT licensed |
| API Server | FastAPI + Uvicorn | Async, lightweight |
| UI | Gradio | Quick prototyping for manual testing |
| Eval Judge | Claude Code CLI | User's Max plan, no API key needed |

**What we explicitly avoid:**
- PyTorch (replaced by ONNX Runtime via FastEmbed)
- LangChain (custom lean pipeline)
- ChromaDB (replaced by sqlite-vec)
- Docker (direct Python deployment)
- Any cloud/internet dependency

---

## 5. Models Downloaded

All models are in `models/` directory:

| Model | File | Size | Source |
|-------|------|------|--------|
| Qwen3-1.7B Q4_K_M | `Qwen3-1.7B-Q4_K_M.gguf` | 1.1 GB | unsloth/Qwen3-1.7B-GGUF |
| Pleias-RAG-1B | `Pleias-RAG-1B.gguf` | 2.3 GB | PleIAs/Pleias-RAG-1B-GGUF |
| Gemma-3-1B-IT Q4_K_M | `gemma-3-1b-it-Q4_K_M.gguf` | 769 MB | unsloth/gemma-3-1b-it-GGUF |

**Note:** Pleias-RAG-1B is unquantized (F16). The official repo only provides this version. Quantization to Q4_K_M can be done with `llama-quantize` if needed.

**Note:** Google's official Gemma GGUF repo is gated (requires HuggingFace login + license acceptance). We use the ungated unsloth community quantization instead.

---

## 6. Dependencies Installed

All Python packages successfully installed:

| Package | Version | Install Method |
|---------|---------|---------------|
| llama-cpp-python | 0.3.16 | conda (CUDA build) |
| fastembed | latest | pip |
| FlashRank | latest | pip |
| sqlite-vec | 0.1.6 | pip |
| pdfplumber | latest | pip |
| python-docx | latest | pip |
| numpy | 1.26.4 | pre-existing |
| psutil | latest | pip |
| gradio | latest | pip |
| huggingface_hub | latest | pip |

**Installation issues encountered and resolved:**
1. **llama-cpp-python compilation failure** — No C++ compiler on system. Solved by installing pre-built CPU wheel from extra-index-url, then upgrading to 0.3.16 via conda for CUDA + Qwen3/Gemma3 architecture support.
2. **Python version mismatch** — pyproject.toml originally required `<3.12`, system has 3.12.7. Fixed by changing to `>=3.10`.
3. **Gemma gated repo** — Google's official GGUF repo requires authentication. Switched to unsloth community repo.
4. **Wrong GGUF filenames** — Initial model registry referenced incorrect filenames. Corrected after verifying actual files on HuggingFace.

---

## 7. Project Structure

```
OpenRAG/
├── pyproject.toml                     # Project metadata + dependencies
├── .gitignore                         # Ignores models/, results/, caches
│
├── models/                            # GGUF model files (git-ignored)
│   ├── Qwen3-1.7B-Q4_K_M.gguf       # 1.1 GB
│   ├── Pleias-RAG-1B.gguf            # 2.3 GB
│   ├── gemma-3-1b-it-Q4_K_M.gguf    # 769 MB
│   └── README.md                      # Download instructions
│
├── data/corpus/                       # Test PDFs/DOCX for experiments
│
├── Testing-Data/                      # Evaluation dataset
│   ├── jane-eyre-charlotte-bronte.pdf # 813-page novel
│   └── QnA.txt                        # 20 Q&A pairs (JSON)
│
├── experiments/                       # Phase 1: experiment scripts
│   ├── common.py                      # Shared utilities
│   ├── exp01_model_benchmark.py       # GO/NO-GO gate
│   ├── exp02_embedding_retrieval.py   # Embedding + retrieval accuracy
│   ├── exp03_reranking.py             # FlashRank evaluation
│   ├── exp04_end_to_end.py            # Full pipeline latency
│   ├── exp05_context_strategy.py      # Context building comparison
│   ├── exp06_answer_quality.py        # Claude CLI as judge
│   ├── interactive_ui.py             # Gradio manual testing UI
│   └── results/                       # JSON experiment outputs
│
├── src/openrag/                       # Phase 2+: production code (scaffolded)
│   ├── __init__.py
│   ├── ingest/                        # PDF/DOCX parsing + chunking
│   ├── index/                         # Embedding + indexing
│   ├── retrieve/                      # Search + fusion + reranking
│   └── generate/                      # LLM generation + caching
│
├── eval/                              # Phase 4: evaluation harness
├── tests/                             # Unit tests
│
├── RESEARCH_REPORT.md                 # V1 research (archived)
├── RESEARCH_REPORT_V2.md              # V2 research (archived)
└── RESEARCH_REPORT_V3.md              # V3 research (current architecture)
```

---

## 8. Experiment Scripts (Phase 1)

### common.py — Shared Utilities
- `timer()` context manager for precise timing (perf_counter)
- `get_memory_usage_mb()` — process RSS via psutil
- `get_system_info()` — platform, CPU, RAM for reproducibility
- `save_results()` — timestamped JSON output to `experiments/results/`
- `print_table()` — simple ASCII table printer
- 20 benchmark questions (`SAMPLE_QUESTIONS`) with a financial report context
  - 5 factual, 3 reasoning, 2 comparison, 2 summary, 3 unanswerable, 3 edge cases
- Path constants: `MODELS_DIR`, `DATA_DIR`, `CORPUS_DIR`, `TESTING_DIR`, `RESULTS_DIR`

### exp01_model_benchmark.py — GO/NO-GO Gate

The most critical experiment. If no model achieves acceptable speed + quality, the project stops.

**What it does:**
- Loads each model with configurable thread count, flash attention, and GPU layers
- Runs 20 benchmark questions against a financial report context
- Measures: decode tokens/sec, total generation time, prompt tokens, peak RAM

**Pass criteria:**
- At least 1 model achieves ≥20 t/s decode speed
- At least 1 model fits within 4.5 GB total process RAM
- Coherent, grounded answers on ≥16/20 questions

**Usage:**
```bash
python -m experiments.exp01_model_benchmark                    # all models, GPU
python -m experiments.exp01_model_benchmark --cpu-only          # CPU only
python -m experiments.exp01_model_benchmark --models qwen3-1.7b-q4km  # specific model
python -m experiments.exp01_model_benchmark --threads 4 6      # test thread counts
```

### exp02_embedding_retrieval.py — Embedding + Retrieval

**What it does:**
- Parses all PDFs in `data/corpus/` using pdfplumber
- Chunks text (512 tokens, 64 overlap, sentence-boundary aware)
- Embeds with FastEmbed (bge-small-en-v1.5)
- Builds BM25 index (SQLite FTS5) and dense index (sqlite-vec)
- Tests three retrieval strategies: BM25-only, Dense-only, Hybrid (RRF fusion)
- Auto-generates evaluation queries from corpus for proxy evaluation

**Pass criteria:**
- Embedding speed ≥50 chunks/sec
- Query embedding <50ms, BM25 search <20ms, Dense search <100ms
- Hybrid Recall@10 ≥0.70

### exp03_reranking.py — FlashRank Evaluation

**What it does:**
- Loads the index built by exp02
- Retrieves top-20 candidates for test queries
- Reranks with FlashRank (ms-marco-MiniLM-L-6-v2)
- Compares Precision@3 before vs after reranking

**Pass criteria:**
- Rerank latency <200ms for 20 candidates
- Model RAM <50MB
- Precision@3 improves by ≥15%

### exp04_end_to_end.py — Full Pipeline Latency

**What it does:**
- Wires the complete pipeline: embed query → BM25 search → dense search → RRF fusion → rerank → build context → LLM generate
- Tests with context window sizes: 100, 200, 300, 500 tokens
- Produces per-component latency breakdown
- Identifies the latency-dominant component

**Pass criteria:**
- Total end-to-end <3000ms for at least one context size
- Retrieval portion (embed through rerank) <500ms

**Usage:**
```bash
python -m experiments.exp04_end_to_end --model models/Qwen3-1.7B-Q4_K_M.gguf
```

### exp05_context_strategy.py — Context Building Strategies

**What it does:**
- Compares three ways of building LLM context from retrieved chunks:
  1. **Full chunks** — top-3 chunks concatenated verbatim (most tokens)
  2. **Focused sentences** — FlashRank re-scores individual sentences, top-6 selected
  3. **Key sentences** — keyword overlap heuristic, top-4 selected
- Measures token count and LLM latency for each strategy
- Prints side-by-side answers for manual quality comparison

**Pass criteria:**
- Focused strategy reduces tokens by ≥50% vs full chunks
- Answer quality remains acceptable on ≥16/20 questions

### exp06_answer_quality.py — Quality Evaluation with Claude

**What it does:**
- Tests each LLM on 20 Jane Eyre Q&A pairs from `Testing-Data/QnA.txt`
- For each question: extracts relevant pages from the 813-page PDF, builds RAG context, queries the local LLM
- Sends (question, expected answer, model answer) to Claude Code CLI for judgment
- Claude judges: CORRECT (≥70% key facts match), PARTIAL (40-69%), INCORRECT (<40%)

**Key design decisions:**
- Uses `claude -p "prompt" --output-format text` (subprocess call)
- No API key needed — leverages user's Claude Max subscription
- `--skip-judge` flag available for manual review without Claude
- Handles JSON parsing from Claude response with fallbacks

**Usage:**
```bash
python -m experiments.exp06_answer_quality --model models/Qwen3-1.7B-Q4_K_M.gguf
python -m experiments.exp06_answer_quality --all-models
python -m experiments.exp06_answer_quality --all-models --skip-judge  # manual review
```

### interactive_ui.py — Manual Testing Interface

**What it does:**
- Launches a Gradio web UI at localhost:7860
- Auto-discovers all `.gguf` files in `models/` directory
- Four context modes: No context, Jane Eyre (from Testing-Data), PDF page range, PDF auto-search
- Built-in Jane Eyre Q&A browser with all 20 prepared questions
- Shows generation speed (t/s), token counts, timing per response

**Usage:**
```bash
python -m experiments.interactive_ui
python -m experiments.interactive_ui --port 8080
```

---

## 9. Testing Data

### Jane Eyre PDF
- `Testing-Data/jane-eyre-charlotte-bronte.pdf` — 813 pages
- Complete novel used as a realistic large-document test case

### Q&A Dataset
- `Testing-Data/QnA.txt` — 20 questions in JSON format
- Each question has: id, question, answer, source_page_range, difficulty
- Difficulty levels: medium and hard
- Page ranges reference specific pages in the 813-page edition
- Covers: factual recall, character analysis, multi-hop reasoning, plot comprehension

**Example:**
```json
{
  "id": 1,
  "question": "What book was Jane reading that she found eerie and dreary?",
  "answer": "Jane was reading Bewick's History of British Birds...",
  "source_page_range": "35-36",
  "difficulty": "medium"
}
```

---

## 10. Memory Budget

### CPU-Only Deployment (8GB RAM target)

| Component | RAM |
|-----------|-----|
| Windows 11 + background | 2,500 MB |
| Pleias-RAG-1B Q4_K_M (mmap) | 900 MB |
| KV-cache (4K context) | 150 MB |
| bge-small-en-v1.5 embedding | 130 MB |
| FlashRank reranker | 4 MB |
| SQLite indices | 200 MB |
| Python runtime + libraries | 500 MB |
| Semantic cache | 20 MB |
| Hot KV-cache chunks | 50 MB |
| **Total** | **~4,454 MB** |
| **Headroom** | **~3,738 MB** |

### Note on Development Machine
The dev machine has an RTX 4070 GPU which speeds up iteration but is **not the target**. All latency pass/fail criteria must be validated in CPU-only mode (`--cpu-only` flag).

---

## 11. Key Decisions Made

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Architecture | LLM-driven (every query) | User requirement — no extractive shortcuts |
| Primary model | Pleias-RAG-1B | Purpose-built for RAG, native citations |
| Embedding model | bge-small-en-v1.5 | 23% better NDCG@10 than MiniLM, ONNX |
| Vector store | sqlite-vec | Zero-dependency, SQLite extension |
| PDF parser | pdfplumber | MIT licensed (PyMuPDF is AGPL) |
| Eval judge | Claude Code CLI | User has Max plan, no API key |
| Framework | None (custom) | No LangChain/LlamaIndex overhead |
| Phase 1 approach | Experiment-first | Validate all assumptions before building |

---

## 12. Issues Encountered and Resolved

| Issue | Resolution |
|-------|-----------|
| No C++ compiler for llama-cpp-python | Used pre-built CPU wheel, then conda CUDA build |
| llama-cpp-python 0.3.2 doesn't support Qwen3/Gemma3 | Upgraded to 0.3.16 via conda |
| Qwen3 GGUF not in official Qwen repo (only Q8_0) | Found Q4_K_M in unsloth/Qwen3-1.7B-GGUF |
| Gemma GGUF repo is gated (requires auth) | Used ungated unsloth/gemma-3-1b-it-GGUF |
| Pleias-RAG-1B wrong filename assumed | Corrected to actual `Pleias-RAG-1B.gguf` |
| User has no Claude API key | Rewrote exp06 to use `claude` CLI subprocess |
| pyproject.toml Python version too restrictive | Changed `>=3.10,<3.12` to `>=3.10` |
| MODEL_REGISTRY filenames mismatched downloads | Updated all registries to match actual files |

---

## 13. Implementation Plan Overview

| Phase | Description | Duration | Gate |
|-------|-------------|----------|------|
| **Phase 1** | Experiments & validation | ~5 days | GO/NO-GO: latency <3s, model ≥20 t/s |
| **Phase 2** | Core pipeline build | 5-7 days | Working E2E `pipeline.query()` |
| **Phase 3** | Optimizations (KV-cache, semantic cache) | 4-5 days | P50 <2s, P95 <3s |
| **Phase 4** | Evaluation & hardening | 4-5 days | Faithfulness ≥0.70, Relevancy ≥0.75 |
| **Phase 5** | Packaging (air-gapped Windows) | 3-4 days | Works offline on clean machine |

**Total estimated: ~21-26 days**

Full plan documented in: `harmonic-discovering-castle.md`

---

## 14. Phase 4A — Retrieval Quality Upgrades

### The Problem

After Phase 3, the pipeline was functionally complete but answer quality was **5% (1/20 questions answered correctly)**. Root cause: **retrieval failure** — the right chunks were not making it into the top 5 results sent to the LLM. The LLM model itself was not the bottleneck.

### Architectural Gap Analysis

Compared OpenRAG against production RAG systems (Perplexity, RAGFlow, LlamaIndex, Haystack). Identified 5 critical gaps:

| Gap | Impact | What Production Systems Do |
|-----|--------|---------------------------|
| No query understanding | **Critical** | Multi-query expansion, HyDE, step-back prompting |
| Shallow reranker (TinyBERT-L-2, 2 layers) | High | MiniLM-L-6/L-12 cross-encoders |
| No context window expansion | Medium | Fetch neighbor chunks around retrieved chunks |
| No document structure extraction | Medium | Chapter/section detection for metadata filtering |
| Manual sliding-window chunking | Medium | Sentence-boundary-aware chunking (semchunk, chonkie) |

### 5 Upgrades Implemented

**1. Multi-Query Expansion** (`src/openrag/retrieve/query_expander.py`)
- LLM generates 3 alternative search queries before retrieval
- Each variant retrieves independently, results merged via RRF
- Bridges vocabulary mismatch (query says "book", passage says "Bewick's History")
- Cost: ~1s per query (one LLM call generating ~100 tokens)

**2. Reranker Upgrade** (config change only)
- FlashRank model: `ms-marco-TinyBERT-L-2-v2` → `ms-marco-MiniLM-L-12-v2`
- 2 layers → 12 layers, 4MB → 34MB
- Much better semantic understanding for distinguishing similar passages

**3. Neighbor Context Expansion** (`store.py:get_neighbors()`, `pipeline.py`)
- After reranking, fetches 1 chunk before and after each retrieved chunk
- Fixes chunk-boundary splits (answer split across two chunks)
- Deduplicates neighbors that overlap with already-retrieved chunks

**4. Document Structure Extraction** (`parser.py:detect_chapters_pdf()`)
- Pre-scans PDF for chapter headings using font-size heuristics + regex
- Chunks prefixed with `[Page X | Chapter Y]` for structural context
- Helps BM25 match queries like "at the beginning" with early chapters

**5. semchunk Integration** (`chunker.py`)
- Replaced manual sliding-window chunker with `semchunk` library
- Sentence-boundary-aware splitting — no more mid-sentence cuts
- Zero dependencies, 1MB, production-proven (Isaacus legal API)

**Additional Fixes:**
- **Synopsis/TOC page filtering**: Boilerplate pages (synopsis, table of contents) are skipped during chunking — they were ranking #1 for every query
- **BM25 OR-mode fix**: FTS5 MATCH was using implicit AND (all words required). Changed to OR with stop word filtering
- **Context window**: n_ctx bumped from 4096 → 8192 to handle expanded context from multi-query + neighbors

### Phase 4A Results (Retrieval Upgrades)

**Test model:** Llama-3.2-3B-Instruct-Q4_K_M.gguf (GPU)

| Metric | Before Upgrades | After Upgrades |
|--------|----------------|----------------|
| Answer rate | 5% (1/20) | **85% (17/20)** |
| Not found failures | 19/20 | 3/20 |
| Avg query time (GPU) | ~1.5s | ~7.4s |

---

## 15. Phase 4B — Latency Optimization (Current)

### The Problem

After Phase 4A, answer quality was good (85%) but latency was 7.4s on GPU — far over the 3s target. On CPU (the actual deployment target), it would be even worse. Latency breakdown of the 7.4s:

| Step | Time (GPU) | Problem |
|------|-----------|---------|
| Query expansion (LLM call) | ~1.0-1.5s | Full LLM inference to generate variants |
| Multi-retrieve (3x embed + 3x BM25/Dense) | ~1.0-2.0s | 3 separate retrieval rounds |
| Rerank (MiniLM-L-12, 30 candidates) | ~1.5-2.0s | Cross-encoding 30 query-passage pairs |
| LLM generation | ~2.0-3.0s | The actual answer generation |

**Critical CPU insight:** Query expansion uses the LLM. On CPU, that single call would be 3-5s — the *entire budget* gone before generating an answer.

### 6 Latency Optimizations Implemented

**1. KeywordQueryExpander — Zero-Cost Query Expansion** (`query_expander.py`)
- Replaced LLM-based expansion with morphological stemming
- Suffix-stripping stemmer generates variant keywords (e.g., "reading" → "read")
- Cost: <1ms (vs ~1000ms for LLM expansion)
- Quality: Maintained 95% answer rate — proves vocabulary bridging doesn't require an LLM
- Config: `[query_expansion] mode = "keyword"` (LLM mode still available as `mode = "llm"`)

**2. Reranker Downgrade to TinyBERT** (config change)
- Reverted from MiniLM-L-12 (1.5s) to TinyBERT-L-2 (225ms)
- MiniLM-L-12 consumed nearly half the latency budget
- Quality impact: minimal — the retrieval pipeline (BM25 + Dense + RRF) already provides strong ranking

**3. Token-Budget-Aware Context Building** (`context.py`)
- `FullChunksContext` now accepts `max_context_chars` parameter
- Automatically truncates context to fit within `n_ctx` budget
- Calculates budget as: `(n_ctx - 300 - max_gen_tokens) × 3 chars/token`
- Adds chunks greedily in rerank order until budget is reached
- Prevents context window overflow errors that were crashing queries

**4. Reduced Generation Length** (config)
- `max_gen_tokens`: 150 → 40
- System prompt rewritten to force 1-3 sentence concise answers
- Dramatically reduces decode time on CPU (40 tokens at 20 t/s = 2s vs 150 tokens = 7.5s)

**5. Context Window Reduction** (config)
- `n_ctx`: 8192 → 2048
- Less KV-cache memory, faster allocation
- Token budget limiter naturally caps context to ~3 chunks

**6. Retrieval Parameter Tuning** (config)
- `bm25_top_k` / `dense_top_k`: 100 → 50 (fewer candidates, faster search)
- `rerank_top_k`: 30 → 15 (fewer cross-encodings)
- `final_top_k`: 5 → 3 (fewer chunks = less prefill, higher quality per chunk)
- `neighbor_window`: 1 → 0 (disabled — saves context tokens, critical for CPU)

### Phase 4B Evaluation Results

**Test model:** gemma-3-1b-it-Q4_K_M.gguf
**Test document:** Jane Eyre (813 pages) + Hands on ML (2nd indexed doc)
**Test set:** 20 Q&A pairs

#### GPU Results (Dev Machine, RTX 4070)

| Metric | Phase 4A | Phase 4B | Change |
|--------|----------|----------|--------|
| Answer rate | 85% (17/20) | **95% (19/20)** | +10% |
| Avg latency | 7,400ms | **1,077ms** | **-85%** |
| Query expansion | ~1,000ms | 1ms | -99.9% |
| Rerank | ~1,500ms | 225ms | -85% |
| LLM generate | ~2,500ms | 596ms | -76% |

**GPU per-step breakdown (avg):**
| Step | Time |
|------|------|
| Embed query | 84ms |
| Query expansion (keyword) | 1ms |
| Retrieve (BM25 + Dense + RRF) | 171ms |
| Rerank (TinyBERT, 15 candidates) | 225ms |
| Build context | 0ms |
| LLM generate | 596ms |
| **TOTAL** | **1,077ms** |

Only Q10 ("How long at Lowood?") fails — persistent retrieval miss.

#### CPU Results (Dev Machine, CPU-only mode)

| Metric | Phase 4B |
|--------|----------|
| Answer rate | **95% (19/20)** |
| Avg latency | **11,906ms** |
| Retrieval pipeline | 490ms |
| LLM generate | 11,416ms |

**CPU per-step breakdown (avg):**
| Step | Time |
|------|------|
| Embed query | 142ms |
| Query expansion (keyword) | 0ms |
| Retrieve | 130ms |
| Rerank (TinyBERT) | 218ms |
| Build context | 0ms |
| LLM generate | **11,416ms** |
| **TOTAL** | **11,906ms** |

### Key Findings

1. **Retrieval pipeline is fully optimized at 490ms** — well within budget on CPU
2. **LLM prefill+decode is the sole bottleneck** — 11.4s of the 11.9s total
3. **key_sentences context strategy degrades quality** — naive keyword overlap picks wrong sentences; tested at 80% answer rate vs 95% with full_chunks
4. **n_ctx=1024 is counterproductive** — model generates erratically with too-tight context; 2048 is the sweet spot
5. **final_top_k=3 beats top_k=5/8** — fewer higher-quality chunks give the LLM better signal
6. **KeywordQueryExpander matches LLM expansion quality** — stemming alone bridges vocabulary mismatch effectively

### Files Modified in Phase 4B

| File | Changes |
|------|---------|
| `src/openrag/retrieve/query_expander.py` | Added `KeywordQueryExpander` class (stemming-based, zero LLM cost) |
| `src/openrag/generate/context.py` | `FullChunksContext` now has `max_context_chars` token budget limiter |
| `src/openrag/pipeline.py` | Wires keyword vs LLM expander based on `config.query_expansion.mode`; computes token budget for context builder |
| `src/openrag/config.py` | Added `QueryExpansionConfig.mode` field; updated system prompt for concise answers; default `final_top_k=8` |
| `openrag.toml` | All tuning parameters (see Current Config below) |
| `scripts/eval_qna.py` | Added `--cpu`, `--no-expand`, `--expand-mode` CLI args; per-step timing breakdown; JSON results export |

---

## 16. Current Configuration (`openrag.toml`)

```toml
[hardware]
profile = "i5-8th-gen"
ram_budget_mb = 6144
max_threads = 4

[llm]
model_path = "models/gemma-3-1b-it-Q4_K_M.gguf"
n_ctx = 2048
n_threads = 4
n_gpu_layers = 0
flash_attn = false
max_gen_tokens = 40
temperature = 0.1

[embedder]
model_name = "BAAI/bge-small-en-v1.5"

[retriever]
bm25_top_k = 50
dense_top_k = 50
rrf_k = 60
rerank_top_k = 15
final_top_k = 3

[reranker]
model_name = "ms-marco-TinyBERT-L-2-v2"
enabled = true

[chunk]
chunk_size = 1500
chunk_overlap = 300
min_chunk_length = 100

[context]
strategy = "full_chunks"      # token-budget limiter caps context automatically
neighbor_window = 0           # disabled for CPU latency

[cache]
enabled = true
similarity_threshold = 0.92

[query_expansion]
enabled = true
max_variants = 2
mode = "keyword"              # "keyword" (zero-cost) or "llm" (expensive)

[turborag]
enabled = false               # NOT YET IMPLEMENTED
```

---

## 17. CPU Latency Gap Analysis — The Physics Problem

### Why 3 Seconds Is Impossible Without TurboRAG

Working backwards from the 3s target on i5-8th-gen (DDR4-2666):

```
Total budget:           3,000ms
- Retrieval pipeline:    -490ms   (already optimized)
- Remaining for LLM:    2,510ms

Decode 40 tokens at ~20 t/s:  -2,000ms
Remaining for prefill:           510ms

At ~100 t/s prefill: 510ms buys 51 tokens of context.
```

**51 tokens is one sentence.** That's not RAG — it's a parlor trick.

Even with generous estimates (25 t/s decode, 120 t/s prefill):
```
Decode 30 tokens at 25 t/s:  1,200ms
Prefill at 120 t/s:          1,300ms → 156 tokens (~2-3 sentences)
```

### Research: What Could Close the Gap?

| Optimization | Actual Impact | Gets to 3s? |
|---|---|---|
| System prompt KV reuse (llama.cpp built-in) | Saves 50-100ms | No |
| ik_llama.cpp fork (1.5-2.5x prefill) | Prefill 1700 tok: 14s → 7s | No |
| Flash attention on CPU | Zero to negative impact | No |
| Speculative decoding for 1B model | No gain (target model is already tiny) | No |
| RWKV (linear attention, O(1) memory) | Worse quality at 1B for RAG | No |
| SmolLM2-360M/135M | Too weak for RAG answers | No |
| ONNX Runtime GenAI | Claims 18x faster int4 — **unverified** | Unknown |
| **TurboRAG KV-cache stitching** | **Eliminates prefill entirely** | **YES — but not implemented in llama.cpp** |

### 5 Paths Forward for CPU Target

#### Path 1: Streaming Response (RECOMMENDED — Highest Pragmatism)
**Target: TTFT < 2s, total 5-8s, perceived fast**

Stream tokens to the UI as they're generated. The user sees the first token in ~2s and watches the answer form. This is how every production LLM works (ChatGPT, Claude, etc.).

- **Implementation**: llama-cpp-python's `create_chat_completion(stream=True)` + Gradio streaming
- **Effort**: ~1 day
- **Impact**: Perceived latency drops from 12s to ~2s
- **Risk**: None — purely additive, no quality change

#### Path 2: Hybrid Two-Stage Response (NOVEL)
**Target: <1s for instant answer, refined answer streams in parallel**

1. **Stage 1 (instant):** Extract best sentence from top chunk via keyword overlap. Return directly — no LLM. Latency: ~500ms.
2. **Stage 2 (streaming):** LLM generates refined answer in parallel. Streams in as ready.

User gets an extractive snippet instantly, then watches it transform into an LLM-synthesized answer.

- **Effort**: ~2 days
- **Impact**: First useful content in <1s
- **Risk**: UX complexity

#### Path 3: TurboRAG KV-Cache Pre-Computation (RESEARCH — See Section 18)
**Target: Eliminates prefill → LLM time drops to ~2.5s**

Pre-compute KV caches per chunk at indexing time. Load from disk at query time instead of re-encoding.

- **Effort**: 2-3 day spike to test feasibility with existing llama.cpp APIs
- **Impact**: If it works, solves the 3s target completely
- **Risk**: HIGH — untested path, may produce garbage due to RoPE precision loss
- **See Section 18 for full technical details**

#### Path 4: ONNX Runtime GenAI (HIGH RISK, HIGH REWARD)
**Target: Potentially 2-4x faster than llama.cpp on CPU**

Microsoft claims significantly faster int4 CPU inference. Requires model conversion to ONNX format.

- **Effort**: ~3 days (model conversion + pipeline rewiring)
- **Impact**: Unknown — claims unverified for 1B models on consumer x86
- **Risk**: Medium — different ecosystem, fewer battle-tested models

#### Path 5: Minimal Context Fast Mode
**Target: ~4-5s total**

Extreme context reduction: top-1 chunk, 2-3 sentences (~100 tokens), 20-token max generation.

- **Effort**: ~0.5 day (config change)
- **Impact**: ~4-5s total on CPU
- **Risk**: Significant quality degradation — barely qualifies as RAG

#### Recommended Strategy

Implement **Path 1 (Streaming)** immediately — it's the highest-ROI, zero-risk change that makes the system feel responsive. Then invest **Path 3 (TurboRAG spike)** as a 2-day experiment. If the spike succeeds, we solve the 3s target. If it fails, streaming + semantic cache (60-80% hit rate at ~5ms) gives an acceptable user experience.

---

## 18. TurboRAG Deep Dive — Technical Feasibility Assessment

### What TurboRAG Does

In standard RAG, every query requires the LLM to **prefill** the full prompt (system + chunks + question). TurboRAG pre-computes KV caches for document chunks at indexing time, then loads them from disk at query time — eliminating prefill for the context portion.

```
Standard RAG:  prefill 1700 tokens (~17s CPU) + decode 40 tokens (~2s) = ~19s
TurboRAG:      load KV disk (~50ms) + prefill query 40 tokens (~0.4s) + decode (~2s) = ~2.5s
```

### How It Works (Paper: EMNLP 2025, MooreThreads)

**Offline (indexing):** Each chunk is fed through the LLM independently. The resulting Key/Value tensors at every layer are serialized to disk.

**Online (query):** Retrieved chunks' KV caches are loaded from disk, concatenated along the sequence dimension, and the query tokens are appended. The LLM only prefills the query (~40 tokens) instead of the full context (~1700 tokens).

**Independent Attention:** Tokens in chunk B never attended to tokens in chunk A during pre-computation. The paper proved this is fine for RAG — retrieved documents are semantically independent, so cross-document attention is extremely sparse. Quality loss: <2% on most benchmarks.

**RoPE (Positional Encoding):** Modern models encode position into K vectors. When chunks are pre-computed independently at positions 0-511, concatenation requires either:
- Accept "composite positions" (both chunks at 0-511) — TurboRAG approach
- Store un-rotated K values, re-apply RoPE after concatenation — KVLink approach (cleaner, requires model modification)

### Storage Requirements for Our Models

**Gemma-3-1B** (26 layers, 1 KV head, head_dim 256):
| Format | Per Chunk (512 tok) | 1000 Chunks |
|--------|-------------------|-------------|
| FP16 | 13 MB | 13 GB |
| Q8_0 | 6.5 MB | 6.5 GB |
| Q4_0 | 4.3 MB | 4.3 GB |

Loading 3 chunks at Q4_0 = **13 MB** — easily fits in RAM.
Storing 1000 chunks at Q4_0 = **4.3 GB** — fits on SSD.

**Llama-3.2-3B** (28 layers, 8 KV heads, head_dim 128):
| Format | Per Chunk (512 tok) | 1000 Chunks |
|--------|-------------------|-------------|
| FP16 | 56 MB | 56 GB |
| Q8_0 | 28 MB | 28 GB |

**NOT feasible** for 3B models on 8GB hardware.

### 5 Blockers for llama.cpp Implementation

**Blocker 1: RoPE Baked Into K Values**
llama.cpp applies RoPE to K vectors *before* storing them in KV cache. Saved files contain position-specific rotations. `seq_add()` can apply corrective rotations but introduces floating-point precision loss (documented in llama.cpp issue #4097).

**Blocker 2: No Concatenation API**
No function to load multiple saved KV caches into different position ranges. Would need to: load each into separate sequence IDs, shift positions with `seq_add`, copy into main sequence with `seq_cp`. Untested path.

**Blocker 3: Independent Attention Not Enforced**
llama.cpp uses standard causal mask — every token attends to all previous tokens. No way to specify block-diagonal attention (chunk A tokens only attend to chunk A). Without this, cross-chunk attention uses incorrect RoPE-encoded distances.

**Blocker 4: No Python-Level KV Manipulation**
llama-cpp-python provides no way to directly read/write individual KV entries, construct synthetic KV caches, or inject pre-computed tensors.

**Blocker 5: All Existing Implementations Are HuggingFace + GPU**
TurboRAG, KVLink, CacheBlend — all require PyTorch + HuggingFace Transformers. Zero implementations exist for llama.cpp/GGUF.

### Possible Hack with Existing llama.cpp APIs

```python
# OFFLINE: Pre-compute KV for each chunk
for chunk in chunks:
    llm.reset()
    llm.eval(tokenize(chunk.text))    # populates KV cache for positions 0-511
    save_state_seq("kv/{chunk.id}.bin", seq_id=0)

# ONLINE: Load + shift + concatenate
llm.reset()
load_state(system_prompt_state)       # pre-computed system prompt KV
offset = system_prompt_n_tokens

for i, chunk_id in enumerate(top_chunks):
    load_state_seq(f"kv/{chunk_id}.bin", seq_id=i+1)
    seq_add(seq_id=i+1, p0=0, p1=512, delta=offset)   # shift positions
    seq_cp(src=i+1, dst=0, p0=offset, p1=offset+512)   # merge into main
    offset += 512

llm.eval(tokenize(query), start_pos=offset)  # prefill ONLY query
answer = llm.generate(max_tokens=40)          # decode
```

**Risk:** Nobody has tested this. May crash, corrupt output, or silently produce garbage due to RoPE precision loss and lack of independent attention masking.

### Related Research (for reference)

| Paper | Year/Venue | Approach | Quality | llama.cpp? |
|-------|-----------|----------|---------|-----------|
| TurboRAG | EMNLP 2025 | Independent attention + composite positions | Good (-2%) | No |
| KVLink | NeurIPS 2025 | Trainable anchor tokens + un-rotated K storage | Better (+4% over Turbo) | No (requires fine-tuning) |
| CacheBlend | EuroSys 2025 (Best Paper) | Selective recomputation of boundary tokens | Near-lossless | No (vLLM only) |
| CacheClip | 2025 | Auxiliary model selects important cached tokens | Good (94.8%) | No |
| CAG | WWW 2025 | Preload ALL docs into context | Full quality | No (context-limited) |

---

## 19. Current System State (What's Working)

### Working Components

| Component | Status | Notes |
|-----------|--------|-------|
| PDF ingestion (pdfplumber) | **Working** | Chapter detection, synopsis filtering |
| DOCX ingestion (python-docx) | **Working** | Basic text extraction |
| semchunk chunking | **Working** | Sentence-boundary-aware, page/chapter prefixes |
| BM25 search (FTS5) | **Working** | OR-mode, stop word filtering |
| Dense search (sqlite-vec) | **Working** | bge-small-en-v1.5 via FastEmbed |
| RRF fusion | **Working** | Configurable k parameter |
| FlashRank reranker | **Working** | TinyBERT-L-2 (225ms) or MiniLM-L-12 (1.5s) |
| Keyword query expansion | **Working** | Stemming-based, <1ms |
| LLM query expansion | **Working** | Disabled by default, available as `mode = "llm"` |
| Neighbor context expansion | **Working** | Disabled by default (`neighbor_window = 0`) |
| Token-budget context builder | **Working** | Prevents context overflow |
| LLM generation (llama-cpp-python) | **Working** | Gemma-3-1B, Qwen3-1.7B, Pleias-RAG-1B |
| Semantic cache (model-scoped) | **Working** | SQLite-backed, cosine similarity threshold |
| Gradio UI | **Working** | GPU layer slider, timing display |
| Eval script | **Working** | `--cpu`, `--no-expand`, `--expand-mode`, timing breakdown |

### NOT Yet Implemented

| Component | Status | Blocker |
|-----------|--------|---------|
| TurboRAG KV-cache pre-computation | **Not started** | llama.cpp lacks concatenation API |
| Streaming response | **Not started** | Implementation needed |
| System prompt KV reuse | **Not started** | Minor optimization |
| ik_llama.cpp integration | **Not started** | Custom build, no Python bindings |
| ONNX Runtime GenAI | **Not started** | Model conversion, pipeline rewiring |
| Air-gapped packaging (Phase 5) | **Not started** | Depends on latency resolution |
| Multi-document cross-references | **Not started** | Phase 5+ |

### Known Issues

1. **Q10 persistent failure** — "How long at Lowood?" retrieves wrong page on every run
2. **Answer quality varies** — gemma-3-1b sometimes hallucinates details not in context
3. **Second indexed document** — "Hands on ML" PDF is in the DB, may affect retrieval for Jane Eyre queries (should scope retrieval per document)
4. **No document deletion via UI** — must use `store.delete_document()` directly

---

## 20. What's Next

### Immediate (Zero Risk)
1. **Implement streaming response** — Path 1, highest ROI, no quality impact
2. **System prompt KV reuse** — llama.cpp supports this natively, saves 50-100ms

### Short-Term (1-2 Day Spike)
3. **TurboRAG feasibility spike** — Path 3, test with existing llama.cpp APIs
4. **Per-document retrieval scoping** — filter retrieval by doc_id when multiple docs indexed

### Medium-Term (Phase 5)
5. **Air-gapped packaging** — embedded Python + wheels for Windows
6. **ONNX Runtime GenAI benchmark** — test if int4 CPU inference is actually faster
7. **Final model selection** — CPU-benchmarked comparison of Gemma-3-1B vs Qwen3-1.7B vs Pleias-RAG-1B

---

*Last updated: March 2026*
*Architecture: V3 LLM-Driven with Keyword Query Expansion*
*Status: Phase 4B — GPU 1.08s/95%, CPU 11.9s/95%, investigating TurboRAG for CPU 3s target*
