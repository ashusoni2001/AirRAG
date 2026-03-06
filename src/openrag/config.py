"""Configuration management. TOML file -> validated dataclasses."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class LLMConfig:
    model_path: str = ""
    n_ctx: int = 2048
    n_threads: int = 4
    n_threads_batch: int = 4
    n_gpu_layers: int = 0  # 0 = CPU only, -1 = all layers to GPU
    flash_attn: bool = False
    max_gen_tokens: int = 30
    temperature: float = 0.1
    top_p: float = 0.9
    system_prompt: str = (
        "Answer the question using ONLY the provided context. "
        "Be concise — 1-3 sentences maximum. Quote key details from the context. "
        'If the context has no relevant information, say "Not found in context."'
    )
    extra_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class EmbedderConfig:
    model_name: str = "BAAI/bge-small-en-v1.5"
    cache_dir: str | None = None


@dataclass
class RetrieverConfig:
    bm25_top_k: int = 100
    dense_top_k: int = 100
    rrf_k: int = 60
    rerank_top_k: int = 20  # candidates sent to reranker
    final_top_k: int = 8  # chunks used for context


@dataclass
class RerankerConfig:
    model_name: str = "ms-marco-TinyBERT-L-2-v2"
    enabled: bool = True


@dataclass
class ChunkConfig:
    chunk_size: int = 512  # characters
    chunk_overlap: int = 64
    min_chunk_length: int = 50


@dataclass
class ContextConfig:
    strategy: str = "full_chunks"  # "full_chunks", "key_sentences", "focused_sentences"
    max_sentences: int = 5
    neighbor_window: int = 1  # chunks before/after each retrieved chunk (0 = disabled)


@dataclass
class TurboRAGConfig:
    enabled: bool = False
    precompute_at_ingest: bool = False
    kv_dir: str = "data/kv_cache"  # directory for KV-cache files


@dataclass
class HardwareProfile:
    profile: str = "i5-8th-gen"  # named profile for documentation
    ram_budget_mb: int = 6144  # 6GB app budget (8GB total - 2GB OS)
    max_threads: int = 4  # i5 8th Gen: 4 physical cores
    kv_cache_mb: int = 512  # LlamaRAMCache budget (MB)


@dataclass
class CacheConfig:
    enabled: bool = False  # Phase 2: off, Phase 3: on
    similarity_threshold: float = 0.92
    max_entries: int = 10000


@dataclass
class QueryExpansionConfig:
    enabled: bool = True
    max_variants: int = 2  # number of alternative queries to generate
    mode: str = "keyword"  # "keyword" (zero-cost stemming) or "llm" (uses LLM, expensive)


@dataclass
class ContextualRetrievalConfig:
    enabled: bool = False
    context_window: int = 2          # surrounding chunks on each side
    max_context_tokens: int = 100    # max LLM output tokens for the prefix
    separator: str = " | "           # separator between prefix and raw chunk text
    system_prompt: str = (
        "You are a document indexing assistant. Given a chunk from a document "
        "and its surrounding context, write a brief 1-2 sentence description "
        "that explains what this chunk is about and where it fits in the document. "
        "Include key entity names, chapter or section info if apparent, and the main topic. "
        "Be concise. Output ONLY the description, nothing else."
    )
    model_path: str = ""             # empty = use same model as llm.model_path
    n_gpu_layers: int = -1           # default: all layers to GPU (for dev machine indexing)


@dataclass
class OpenRAGConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    retriever: RetrieverConfig = field(default_factory=RetrieverConfig)
    reranker: RerankerConfig = field(default_factory=RerankerConfig)
    chunk: ChunkConfig = field(default_factory=ChunkConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    turborag: TurboRAGConfig = field(default_factory=TurboRAGConfig)
    hardware: HardwareProfile = field(default_factory=HardwareProfile)
    cache: CacheConfig = field(default_factory=CacheConfig)
    query_expansion: QueryExpansionConfig = field(default_factory=QueryExpansionConfig)
    contextual_retrieval: ContextualRetrievalConfig = field(default_factory=ContextualRetrievalConfig)
    db_path: str = "openrag.db"

    @classmethod
    def from_toml(cls, path: str | Path) -> OpenRAGConfig:
        """Load config from TOML file. Missing keys use defaults."""
        with open(path, "rb") as f:
            data = tomllib.load(f)

        config = cls()
        _merge_section(config.llm, data.get("llm", {}))
        _merge_section(config.embedder, data.get("embedder", {}))
        _merge_section(config.retriever, data.get("retriever", {}))
        _merge_section(config.reranker, data.get("reranker", {}))
        _merge_section(config.chunk, data.get("chunk", {}))
        _merge_section(config.context, data.get("context", {}))
        _merge_section(config.turborag, data.get("turborag", {}))
        _merge_section(config.hardware, data.get("hardware", {}))
        _merge_section(config.cache, data.get("cache", {}))
        _merge_section(config.query_expansion, data.get("query_expansion", {}))
        _merge_section(config.contextual_retrieval, data.get("contextual_retrieval", {}))

        if "db_path" in data:
            config.db_path = data["db_path"]

        return config

    @classmethod
    def default(cls) -> OpenRAGConfig:
        """Return config with all defaults."""
        return cls()


def _merge_section(target: object, data: dict[str, Any]) -> None:
    """Merge dict values into a dataclass, ignoring unknown keys."""
    for key, value in data.items():
        if hasattr(target, key):
            setattr(target, key, value)
