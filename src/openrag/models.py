"""Model registry — tested GGUF models with HuggingFace download metadata."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """Metadata for a downloadable model."""

    name: str  # short name used in CLI
    filename: str  # GGUF filename on disk
    repo_id: str  # HuggingFace repo
    size_mb: int  # approximate download size
    params: str  # parameter count label
    quant: str  # quantization type
    description: str
    recommended_n_ctx: int = 2048
    recommended_gpu_layers: int = 0  # 0 = CPU-only default


# All models tested and validated with OpenRAG
MODEL_REGISTRY: dict[str, ModelInfo] = {
    "llama-3.2-3b": ModelInfo(
        name="llama-3.2-3b",
        filename="Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        repo_id="bartowski/Llama-3.2-3B-Instruct-GGUF",
        size_mb=2019,
        params="3B",
        quant="Q4_K_M",
        description="Best quality for RAG on 8GB hardware. Recommended.",
        recommended_n_ctx=2048,
    ),
    "llama-3.2-1b": ModelInfo(
        name="llama-3.2-1b",
        filename="llama-3.2-1b-instruct-q4_k_m.gguf",
        repo_id="bartowski/Llama-3.2-1B-Instruct-GGUF",
        size_mb=776,
        params="1B",
        quant="Q4_K_M",
        description="Fastest Llama variant. Lower quality than 3B.",
        recommended_n_ctx=2048,
    ),
    "gemma-3-1b": ModelInfo(
        name="gemma-3-1b",
        filename="gemma-3-1b-it-Q4_K_M.gguf",
        repo_id="unsloth/gemma-3-1b-it-GGUF",
        size_mb=769,
        params="1B",
        quant="Q4_K_M",
        description="Google Gemma 3. Good balance of speed and quality.",
        recommended_n_ctx=2048,
    ),
    "qwen3-1.7b": ModelInfo(
        name="qwen3-1.7b",
        filename="Qwen3-1.7B-Q4_K_M.gguf",
        repo_id="unsloth/Qwen3-1.7B-GGUF",
        size_mb=1100,
        params="1.7B",
        quant="Q4_K_M",
        description="Alibaba Qwen3. Has thinking mode (<think> tags).",
        recommended_n_ctx=2048,
    ),
    "qwen3-4b": ModelInfo(
        name="qwen3-4b",
        filename="Qwen3-4B-Q4_K_M.gguf",
        repo_id="unsloth/Qwen3-4B-GGUF",
        size_mb=2600,
        params="4B",
        quant="Q4_K_M",
        description="Larger Qwen3. Needs ~5GB RAM, tight on 8GB hardware.",
        recommended_n_ctx=2048,
    ),
    "pleias-rag-1b": ModelInfo(
        name="pleias-rag-1b",
        filename="Pleias-RAG-1B.gguf",
        repo_id="PleIAs/Pleias-RAG-1B-GGUF",
        size_mb=2300,
        params="1B",
        quant="F16",
        description="Purpose-built for RAG with native citations. Unquantized (large).",
        recommended_n_ctx=2048,
    ),
    "pleias-rag-1b-q4": ModelInfo(
        name="pleias-rag-1b-q4",
        filename="Pleias-RAG-1B-Q4_K_M.gguf",
        repo_id="PleIAs/Pleias-RAG-1B-GGUF",
        size_mb=700,
        params="1B",
        quant="Q4_K_M",
        description="Quantized Pleias-RAG. Smaller but lower quality.",
        recommended_n_ctx=2048,
    ),
}


def get_model(name: str) -> ModelInfo | None:
    """Look up a model by short name."""
    return MODEL_REGISTRY.get(name)


def list_models() -> list[ModelInfo]:
    """Return all registered models."""
    return list(MODEL_REGISTRY.values())
