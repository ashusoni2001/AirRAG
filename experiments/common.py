"""
OpenRAG Experiment Utilities
============================
Shared timing, memory monitoring, and result saving for all experiments.
"""

import time
import json
import os
import platform
from pathlib import Path
from dataclasses import dataclass, field, asdict
from contextlib import contextmanager
from typing import Any

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

# Paths
ROOT_DIR = Path(__file__).parent.parent
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"
CORPUS_DIR = DATA_DIR / "corpus"
TESTING_DIR = ROOT_DIR / "Testing-Data"
RESULTS_DIR = Path(__file__).parent / "results"


@dataclass
class TimingResult:
    """Holds timing info from a timed block."""
    operation: str
    duration_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@contextmanager
def timer(operation_name: str):
    """Context manager that yields a TimingResult populated on exit.

    Usage:
        with timer("embed_query") as t:
            result = embed(query)
        print(f"Took {t.duration_ms:.1f}ms")
    """
    result = TimingResult(operation=operation_name)
    start = time.perf_counter()
    yield result
    result.duration_ms = (time.perf_counter() - start) * 1000


def get_memory_usage_mb() -> float:
    """Current process RSS in MB. Returns 0 if psutil not installed."""
    if not HAS_PSUTIL:
        return 0.0
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def get_system_info() -> dict:
    """Collect system info for reproducibility."""
    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "cpu_count_logical": os.cpu_count(),
    }
    if HAS_PSUTIL:
        mem = psutil.virtual_memory()
        info["ram_total_mb"] = mem.total / (1024 * 1024)
        info["ram_available_mb"] = mem.available / (1024 * 1024)
        info["cpu_count_physical"] = psutil.cpu_count(logical=False)
    return info


def save_results(experiment_name: str, results: dict) -> Path:
    """Save experiment results as timestamped JSON."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    path = RESULTS_DIR / f"{experiment_name}_{timestamp}.json"

    # Add system info and timestamp
    results["_system_info"] = get_system_info()
    results["_timestamp"] = timestamp

    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"Results saved: {path}")
    print(f"{'='*60}")
    return path


def print_table(headers: list[str], rows: list[list], title: str = ""):
    """Simple table printer (no tabulate dependency required)."""
    if title:
        print(f"\n--- {title} ---")

    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(cell)))

    header_line = " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers))
    separator = "-+-".join("-" * w for w in col_widths)
    print(header_line)
    print(separator)
    for row in rows:
        print(" | ".join(str(cell).ljust(col_widths[i]) for i, cell in enumerate(row)))


# ─── Sample Questions for Model Benchmarking ────────────────────────────────

BENCHMARK_CONTEXT = """The quarterly financial report for FY2025 Q3 shows total revenue of $847.3 million,
representing a 12.4% year-over-year increase. Operating expenses were $623.1 million, resulting in an
operating income of $224.2 million. The company's cloud services division contributed $412.8 million,
accounting for 48.7% of total revenue. Research and development spending increased to $156.2 million,
up 18.3% from the previous quarter. The board approved a dividend of $0.45 per share, payable on
March 15, 2026. Net income attributable to shareholders was $187.6 million, or $2.34 per diluted share.
The company maintained a strong cash position of $2.1 billion. Headcount grew by 340 employees to
reach 12,847 total. Customer retention rate remained stable at 94.2%. The European market showed
particularly strong growth at 22.1%, while the North American market grew 8.7%. Management guidance
for Q4 projects revenue between $870-$890 million. The company completed the acquisition of DataSync
Corp for $234 million in an all-cash transaction. Free cash flow for the quarter was $198.4 million.
Capital expenditures totaled $89.3 million, primarily for data center expansion. The company's debt-to-equity
ratio improved to 0.42 from 0.51 in the previous quarter."""


SAMPLE_QUESTIONS = [
    # Factual (single-hop, answer is directly in context)
    {"question": "What was the total revenue in Q3 FY2025?", "type": "factual",
     "expected_answer": "$847.3 million"},
    {"question": "How much did the cloud services division contribute?", "type": "factual",
     "expected_answer": "$412.8 million"},
    {"question": "What is the dividend per share?", "type": "factual",
     "expected_answer": "$0.45 per share"},
    {"question": "What was the customer retention rate?", "type": "factual",
     "expected_answer": "94.2%"},
    {"question": "How many total employees does the company have?", "type": "factual",
     "expected_answer": "12,847"},

    # Calculation / reasoning (requires combining facts from context)
    {"question": "What percentage of revenue went to R&D?", "type": "reasoning",
     "expected_answer": "~18.4% (156.2/847.3)"},
    {"question": "What was the operating margin?", "type": "reasoning",
     "expected_answer": "~26.5% (224.2/847.3)"},
    {"question": "How much did headcount grow relative to the acquisition cost?", "type": "reasoning",
     "expected_answer": "340 employees, acquisition cost $234M"},

    # Comparison
    {"question": "Which market grew faster, European or North American?", "type": "comparison",
     "expected_answer": "European (22.1% vs 8.7%)"},
    {"question": "Did R&D spending grow faster than revenue?", "type": "comparison",
     "expected_answer": "Yes, R&D grew 18.3% vs revenue 12.4%"},

    # Summary
    {"question": "Summarize the company's financial performance in Q3.", "type": "summary",
     "expected_answer": "Strong quarter with 12.4% revenue growth to $847.3M"},
    {"question": "What are the key growth drivers mentioned?", "type": "summary",
     "expected_answer": "Cloud services (48.7% of revenue), European market (22.1% growth)"},

    # Metadata / specific detail
    {"question": "When is the dividend payable?", "type": "factual",
     "expected_answer": "March 15, 2026"},
    {"question": "What company was acquired and for how much?", "type": "factual",
     "expected_answer": "DataSync Corp for $234 million"},
    {"question": "What is the Q4 revenue guidance?", "type": "factual",
     "expected_answer": "$870-$890 million"},

    # Unanswerable (tests hallucination resistance)
    {"question": "Who is the CEO of the company?", "type": "unanswerable",
     "expected_answer": "NOT IN CONTEXT"},
    {"question": "What was the stock price at the end of Q3?", "type": "unanswerable",
     "expected_answer": "NOT IN CONTEXT"},
    {"question": "How many data centers does the company operate?", "type": "unanswerable",
     "expected_answer": "NOT IN CONTEXT"},

    # Edge cases
    {"question": "What was the free cash flow and how does it compare to capex?", "type": "reasoning",
     "expected_answer": "FCF $198.4M vs capex $89.3M"},
    {"question": "What is the debt-to-equity ratio trend?", "type": "factual",
     "expected_answer": "Improved from 0.51 to 0.42"},
]


def load_sample_questions() -> list[dict]:
    """Return the 20 benchmark questions with expected answers."""
    return SAMPLE_QUESTIONS
