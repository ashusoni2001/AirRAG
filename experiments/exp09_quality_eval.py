"""Experiment 9: Answer Quality Evaluation (Full Pipeline + Claude CLI Judge)
=============================================================================
Runs the complete OpenRAG pipeline (ingest → retrieve → rerank → generate) on
all 20 Jane Eyre QnA pairs and judges answer correctness using Claude Code CLI.

Unlike exp06 (raw llama-cpp with page extraction), this tests the actual
production pipeline. Unlike exp08 (latency/memory only), this measures
answer quality.

Requires:
  - Testing-Data/jane-eyre-charlotte-bronte.pdf
  - Testing-Data/QnA.txt
  - `claude` CLI installed and authenticated (Claude Max plan)
  - GGUF model in models/

Run (two steps):
    Step 1 — Generate answers (runs pipeline, no Claude CLI needed):
        conda run -n openrag --live-stream python -m experiments.exp09_quality_eval --generate

    Step 2 — Judge answers (runs Claude CLI on saved answers):
        python -m experiments.exp09_quality_eval --judge
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from openrag.config import OpenRAGConfig
from openrag.pipeline import Pipeline
from openrag.utils import check_memory_budget, detect_llama_build, get_memory_mb, get_system_info

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "openrag.toml"
JANE_EYRE = ROOT / "Testing-Data" / "jane-eyre-charlotte-bronte.pdf"
TEST_DB = ROOT / "data" / "quality_eval.db"
QNA_PATH = ROOT / "Testing-Data" / "QnA.txt"
RESULTS_PATH = ROOT / "experiments" / "results" / "exp09_quality_eval.json"

# Quality targets
CORRECT_TARGET_PCT = 60   # >=60% CORRECT
WEIGHTED_TARGET_PCT = 75  # >=75% weighted (CORRECT + 0.5*PARTIAL)

LATENCY_TARGET_MS = 10000  # carry over from exp08

# ─── Claude CLI Judge ──────────────────────────────────────────────────────

JUDGE_PROMPT = """You are evaluating a RAG system's answer about the novel "Jane Eyre" by Charlotte Brontë.

Compare the MODEL ANSWER against the EXPECTED ANSWER. The model answer does NOT need to be word-for-word identical. Judge whether the model captured the core factual content.

Rules:
- CORRECT: Model captures >=70% of key facts correctly
- PARTIAL: Model captures 40-69% of key facts, or mixes right and wrong
- INCORRECT: Model captures <40% or has major factual errors/hallucinations

QUESTION: {question}

EXPECTED ANSWER: {expected}

MODEL ANSWER: {model_answer}

Respond with ONLY this JSON, nothing else:
{{"verdict": "CORRECT" or "PARTIAL" or "INCORRECT", "score": <0.0-1.0>, "reasoning": "<1-2 sentences>"}}"""


def check_claude_cli() -> bool:
    """Check if claude CLI is available and working."""
    try:
        result = subprocess.run(
            ["claude", "-p", "Reply with just: OK", "--output-format", "text"],
            capture_output=True, text=True, timeout=30, encoding="utf-8",
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def judge_with_claude_cli(question: str, expected: str, model_answer: str) -> dict:
    """Use `claude` CLI to judge the answer. No API key needed."""
    prompt = JUDGE_PROMPT.format(
        question=question, expected=expected, model_answer=model_answer,
    )

    try:
        result = subprocess.run(
            ["claude", "-p", prompt, "--output-format", "text"],
            capture_output=True, text=True, timeout=60, encoding="utf-8",
        )

        response_text = result.stdout.strip()

        if result.returncode != 0:
            error_msg = result.stderr.strip() if result.stderr else "Unknown error"
            return {"verdict": "ERROR", "score": 0.0, "reasoning": f"CLI error: {error_msg[:200]}"}

        # Parse JSON from response (Claude may wrap it in markdown)
        json_str = response_text
        if "```" in json_str:
            match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', json_str, re.DOTALL)
            if match:
                json_str = match.group(1)

        if not json_str.startswith("{"):
            start = json_str.find("{")
            end = json_str.rfind("}") + 1
            if start >= 0 and end > start:
                json_str = json_str[start:end]

        parsed = json.loads(json_str)
        return {
            "verdict": parsed.get("verdict", "ERROR"),
            "score": float(parsed.get("score", 0.0)),
            "reasoning": parsed.get("reasoning", ""),
        }

    except subprocess.TimeoutExpired:
        return {"verdict": "ERROR", "score": 0.0, "reasoning": "Claude CLI timed out (60s)"}
    except json.JSONDecodeError:
        text_lower = response_text.lower() if response_text else ""
        if "correct" in text_lower and "incorrect" not in text_lower:
            return {"verdict": "CORRECT", "score": 0.7, "reasoning": response_text[:200]}
        elif "incorrect" in text_lower:
            return {"verdict": "INCORRECT", "score": 0.2, "reasoning": response_text[:200]}
        elif "partial" in text_lower:
            return {"verdict": "PARTIAL", "score": 0.5, "reasoning": response_text[:200]}
        return {"verdict": "ERROR", "score": 0.0, "reasoning": f"Parse error: {response_text[:200]}"}
    except FileNotFoundError:
        return {"verdict": "ERROR", "score": 0.0,
                "reasoning": "claude CLI not found. Install: npm install -g @anthropic-ai/claude-code"}
    except Exception as e:
        return {"verdict": "ERROR", "score": 0.0, "reasoning": f"Error: {str(e)[:200]}"}


# ─── Intermediate file for two-step workflow ──────────────────────────────
ANSWERS_PATH = ROOT / "experiments" / "results" / "exp09_answers.json"


# ─── Main ──────────────────────────────────────────────────────────────────

def print_header(title: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


def print_summary(results: list[dict], hw_profile: dict | None = None) -> dict:
    """Print and return summary statistics. Used by both --generate and --judge."""
    total = len(results)
    correct = sum(1 for r in results if r.get("verdict") == "CORRECT")
    partial = sum(1 for r in results if r.get("verdict") == "PARTIAL")
    incorrect = sum(1 for r in results if r.get("verdict") == "INCORRECT")
    errors = sum(1 for r in results if r.get("verdict") == "ERROR")
    avg_score = sum(r.get("score", 0) for r in results) / total if total else 0

    accuracy_pct = round(correct / total * 100, 1) if total else 0
    weighted_pct = round((correct + partial * 0.5) / total * 100, 1) if total else 0

    print(f"Total questions:    {total}")
    print(f"CORRECT:            {correct}/{total}")
    print(f"PARTIAL:            {partial}/{total}")
    print(f"INCORRECT:          {incorrect}/{total}")
    print(f"ERROR:              {errors}/{total}")
    print(f"Accuracy:           {accuracy_pct}%")
    print(f"Weighted accuracy:  {weighted_pct}% (CORRECT + 0.5*PARTIAL)")
    print(f"Average score:      {avg_score:.3f}")

    # By difficulty
    print(f"\nBy Difficulty:")
    for diff in ["easy", "medium", "hard"]:
        diff_results = [r for r in results if r.get("difficulty") == diff]
        if not diff_results:
            continue
        d_correct = sum(1 for r in diff_results if r["verdict"] == "CORRECT")
        d_partial = sum(1 for r in diff_results if r["verdict"] == "PARTIAL")
        d_avg = sum(r.get("score", 0) for r in diff_results) / len(diff_results)
        print(f"  {diff:6s}: {d_correct}/{len(diff_results)} correct, "
              f"{d_partial} partial, avg score {d_avg:.3f}")

    # Latency
    non_cache = [r for r in results if not r.get("from_cache")]
    if non_cache:
        avg_latency = sum(r.get("total_ms", 0) for r in non_cache) / len(non_cache)
        avg_llm = sum(r.get("llm_ms", 0) for r in non_cache) / len(non_cache)
        latency_pass = sum(1 for r in non_cache if r.get("total_ms", 0) <= LATENCY_TARGET_MS)
        print(f"\nLatency (non-cached):")
        print(f"  Avg total:        {avg_latency:.0f}ms")
        print(f"  Avg LLM:          {avg_llm:.0f}ms")
        print(f"  Under {LATENCY_TARGET_MS / 1000:.0f}s:        {latency_pass}/{len(non_cache)}")

    # Memory
    peak_memory = max((r.get("memory_mb", 0) for r in results), default=0)
    if peak_memory > 0:
        ram_budget = hw_profile.get("ram_budget_mb", 6144) if hw_profile else 6144
        print(f"\nMemory:")
        print(f"  Peak:             {peak_memory:.0f}MB")
        print(f"  Budget:           {ram_budget}MB")

    return {
        "total": total, "correct": correct, "partial": partial,
        "incorrect": incorrect, "error": errors,
        "accuracy_pct": accuracy_pct, "weighted_accuracy_pct": weighted_pct,
        "avg_score": round(avg_score, 3),
    }


def run_generate():
    """Step 1: Run the full OpenRAG pipeline on all QnA pairs, save answers."""
    print_header("PHASE 4 STEP 1: GENERATE ANSWERS (Full Pipeline)")
    info = get_system_info()
    build = detect_llama_build()
    print(f"Platform:     {info['platform']}")
    print(f"llama-cpp:    {build} build")

    # Load Config & Pipeline
    if TEST_DB.exists():
        TEST_DB.unlink()

    config = OpenRAGConfig.from_toml(CONFIG_PATH)
    config.db_path = str(TEST_DB)

    hw = config.hardware
    print(f"Hardware:     {hw.profile} ({hw.max_threads} threads, {hw.ram_budget_mb}MB budget)")
    print(f"LLM:          {config.llm.model_path}")
    print(f"Context:      {config.context.strategy}")

    print_header("LOADING PIPELINE")
    t0 = time.perf_counter()
    pipeline = Pipeline(config)
    pipeline.load()
    load_ms = (time.perf_counter() - t0) * 1000
    print(f"Loaded in {load_ms:.0f}ms | RSS: {get_memory_mb():.0f}MB")

    # Ingest
    print_header("INDEXING JANE EYRE")
    t0 = time.perf_counter()
    doc = pipeline.ingest(JANE_EYRE)
    ingest_ms = (time.perf_counter() - t0) * 1000
    print(f"Pages: {doc.num_pages} | Chunks: {doc.num_chunks} | Time: {ingest_ms / 1000:.1f}s")

    # Load QnA
    qna_data = json.loads(QNA_PATH.read_text(encoding="utf-8"))
    qna_pairs = qna_data["questions"]
    print(f"\n{len(qna_pairs)} questions loaded")

    # Query all
    print_header("QUERYING (20 questions)")
    results = []
    peak_memory = 0.0

    for i, qa in enumerate(qna_pairs):
        q = qa["question"]
        expected = qa["answer"]
        difficulty = qa.get("difficulty", "unknown")

        result = pipeline.query(q)
        t = result.timings
        total_ms = t.get("total_ms", 0)
        llm_ms = t.get("llm_generate_ms", 0)
        mem_now = t.get("memory_mb", get_memory_mb())
        peak_memory = max(peak_memory, mem_now)

        model_answer = result.answer
        chunks_used = [
            {"text": rc.chunk.text[:100], "score": round(rc.score, 4), "source": rc.chunk.source}
            for rc in result.chunks[:3]
        ]

        latency_ok = total_ms <= LATENCY_TARGET_MS or result.from_cache
        tag = "[CACHE]" if result.from_cache else ("PASS" if latency_ok else "FAIL")

        print(f"  Q{i + 1:02d} [{difficulty:6s}] {total_ms:6.0f}ms [{tag}] {model_answer[:60]}...")

        results.append({
            "id": qa.get("id", i + 1),
            "question": q,
            "expected_answer": expected,
            "model_answer": model_answer,
            "difficulty": difficulty,
            "total_ms": round(total_ms, 1),
            "llm_ms": round(llm_ms, 1),
            "from_cache": result.from_cache,
            "memory_mb": round(mem_now, 1),
            "chunks_used": chunks_used,
            "token_usage": result.token_usage or {},
        })

    pipeline.unload()

    # Save intermediate answers
    ANSWERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "system_info": info,
        "hardware_profile": {
            "profile": hw.profile,
            "max_threads": hw.max_threads,
            "ram_budget_mb": hw.ram_budget_mb,
        },
        "llama_build": build,
        "model": config.llm.model_path,
        "context_strategy": config.context.strategy,
        "load_ms": round(load_ms, 1),
        "ingest_ms": round(ingest_ms, 1),
        "num_chunks": doc.num_chunks,
        "peak_memory_mb": round(peak_memory, 1),
        "results": results,
    }
    with open(ANSWERS_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)

    print(f"\nAnswers saved to: {ANSWERS_PATH}")
    print(f"Peak memory: {peak_memory:.0f}MB")
    print(f"\nNext step: python -m experiments.exp09_quality_eval --judge")


def run_judge():
    """Step 2: Judge saved answers using Claude CLI."""
    print_header("PHASE 4 STEP 2: JUDGE ANSWERS (Claude CLI)")

    if not ANSWERS_PATH.exists():
        print(f"ERROR: No answers file at {ANSWERS_PATH}")
        print("Run --generate first.")
        sys.exit(1)

    # Check Claude CLI
    print("Checking Claude CLI...", end=" ", flush=True)
    if not check_claude_cli():
        print("FAILED")
        print("ERROR: Claude CLI not responding.")
        sys.exit(1)
    print("OK")

    # Load answers
    data = json.loads(ANSWERS_PATH.read_text(encoding="utf-8"))
    results = data["results"]
    hw_profile = data.get("hardware_profile", {})
    print(f"\nLoaded {len(results)} answers from {ANSWERS_PATH.name}")
    print(f"Model: {data.get('model', '?')}")
    print(f"Context: {data.get('context_strategy', '?')}")

    # Judge each
    print_header("JUDGING (20 answers)")

    for i, r in enumerate(results):
        q = r["question"]
        expected = r["expected_answer"]
        model_answer = r["model_answer"]
        difficulty = r.get("difficulty", "?")

        print(f"\n  Q{r.get('id', i + 1):02d} [{difficulty:6s}] {q[:55]}...")
        print(f"  Model: {model_answer[:70]}...")
        print(f"  Judging...", end=" ", flush=True)

        t0 = time.perf_counter()
        judgment = judge_with_claude_cli(q, expected, model_answer)
        judge_ms = (time.perf_counter() - t0) * 1000

        r["verdict"] = judgment["verdict"]
        r["score"] = judgment["score"]
        r["reasoning"] = judgment.get("reasoning", "")
        r["judge_ms"] = round(judge_ms, 1)

        icon = {"CORRECT": "+", "PARTIAL": "~", "INCORRECT": "X", "ERROR": "!"}[judgment["verdict"]]
        print(f"[{icon}] {judgment['verdict']} (score={judgment['score']:.2f}) | {judge_ms:.0f}ms")
        if judgment.get("reasoning"):
            print(f"  Reason: {judgment['reasoning'][:100]}")

    # Summary
    print_header("RESULTS SUMMARY")
    summary = print_summary(results, hw_profile)

    # Verdict
    print_header("VERDICT")
    quality_ok = summary["accuracy_pct"] >= CORRECT_TARGET_PCT
    weighted_ok = summary["weighted_accuracy_pct"] >= WEIGHTED_TARGET_PCT
    peak_memory = data.get("peak_memory_mb", 0)
    ram_budget = hw_profile.get("ram_budget_mb", 6144)
    memory_ok = peak_memory <= ram_budget

    print(f"  Quality (>={CORRECT_TARGET_PCT}% correct):   {'PASS' if quality_ok else 'FAIL'} ({summary['accuracy_pct']}%)")
    print(f"  Weighted (>={WEIGHTED_TARGET_PCT}% weighted): {'PASS' if weighted_ok else 'FAIL'} ({summary['weighted_accuracy_pct']}%)")
    print(f"  Memory (<{ram_budget}MB):       {'PASS' if memory_ok else 'FAIL'} ({peak_memory:.0f}MB)")
    print()

    overall = "PASS" if (quality_ok and weighted_ok and memory_ok) else "FAIL"
    print(f"  OVERALL: {overall}")

    # Save final results
    data["summary"] = summary
    data["judge"] = "claude-code-cli"
    data["by_difficulty"] = {
        diff: {
            "total": len([r for r in results if r.get("difficulty") == diff]),
            "correct": len([r for r in results if r.get("difficulty") == diff and r.get("verdict") == "CORRECT"]),
            "partial": len([r for r in results if r.get("difficulty") == diff and r.get("verdict") == "PARTIAL"]),
            "avg_score": round(
                sum(r.get("score", 0) for r in results if r.get("difficulty") == diff)
                / max(1, len([r for r in results if r.get("difficulty") == diff])),
                3,
            ),
        }
        for diff in ["easy", "medium", "hard"]
    }
    data["overall_verdict"] = overall
    data["results"] = results

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"\nFinal results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 4: Answer Quality Evaluation")
    parser.add_argument("--generate", action="store_true",
                        help="Step 1: Run pipeline and generate answers (no Claude CLI needed)")
    parser.add_argument("--judge", action="store_true",
                        help="Step 2: Judge saved answers with Claude CLI")
    args = parser.parse_args()

    if not args.generate and not args.judge:
        print("Usage:")
        print("  Step 1: python -m experiments.exp09_quality_eval --generate")
        print("  Step 2: python -m experiments.exp09_quality_eval --judge")
        sys.exit(1)

    if args.generate:
        run_generate()
    if args.judge:
        run_judge()
