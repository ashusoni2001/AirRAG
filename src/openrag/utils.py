"""Shared utilities for memory monitoring and diagnostics."""
from __future__ import annotations

import os
import platform

try:
    import psutil

    _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False


def get_memory_mb() -> float:
    """Current process RSS in MB. Returns 0.0 if psutil unavailable."""
    if not _HAS_PSUTIL:
        return 0.0
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def check_memory_budget(budget_mb: int, label: str = "") -> dict:
    """Check if current memory usage is within budget.

    Returns dict with usage info and a warning message if over budget.
    """
    current = get_memory_mb()
    over = current > budget_mb
    result = {
        "current_mb": round(current, 1),
        "budget_mb": budget_mb,
        "within_budget": not over,
    }
    if over:
        result["warning"] = (
            f"MEMORY OVER BUDGET{f' ({label})' if label else ''}: "
            f"{current:.0f}MB / {budget_mb}MB "
            f"(+{current - budget_mb:.0f}MB over)"
        )
    return result


def get_system_info() -> dict:
    """Collect system info for benchmark reports."""
    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "cpu_count_logical": os.cpu_count(),
    }
    if _HAS_PSUTIL:
        mem = psutil.virtual_memory()
        info["ram_total_mb"] = round(mem.total / (1024 * 1024))
        info["ram_available_mb"] = round(mem.available / (1024 * 1024))
        info["cpu_count_physical"] = psutil.cpu_count(logical=False)
    return info


def detect_llama_build() -> str:
    """Detect if llama-cpp-python was built with CUDA or is CPU-only."""
    try:
        import llama_cpp

        # Check if CUDA symbols are present
        if hasattr(llama_cpp, "GGML_USE_CUDA") or hasattr(llama_cpp, "llama_supports_gpu_offload"):
            return "cuda"
        # Try loading and checking for GPU support
        return "unknown"
    except ImportError:
        return "not_installed"
