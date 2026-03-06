"""
Experiment 6: Answer Quality Evaluation (Claude Code CLI as Judge)
===================================================================
Tests each LLM on 20 Jane Eyre Q&A pairs. Uses Claude Code CLI (`claude`)
to judge whether answers are contextually correct (70-80% semantic match).

No API key needed — uses your Claude Max plan via the CLI.

Pipeline per question:
  1. Parse relevant pages from Jane Eyre PDF
  2. Build RAG context from parsed pages
  3. Send to local LLM → get answer
  4. Send (question, expected, model_answer) to `claude` CLI → get verdict

Requires:
  - Testing-Data/jane-eyre-charlotte-bronte.pdf
  - Testing-Data/QnA.txt
  - `claude` CLI installed and authenticated (Claude Max plan)
  - GGUF models in models/

Usage:
  python -m experiments.exp06_answer_quality --model models/qwen3-1.7b-q4_k_m.gguf
  python -m experiments.exp06_answer_quality --all-models
"""

import argparse
import json
import subprocess
import gc
import sys
from pathlib import Path

from experiments.common import (
    ROOT_DIR,
    MODELS_DIR,
    TESTING_DIR,
    get_memory_usage_mb,
    print_table,
    save_results,
    timer,
)

NOVEL_PATH = TESTING_DIR / "jane-eyre-charlotte-bronte.pdf"
QNA_PATH = TESTING_DIR / "QnA.txt"

# Models to test (same registry as exp01)
MODEL_REGISTRY = {
    "qwen3-1.7b-q4km": {
        "path": MODELS_DIR / "Qwen3-1.7B-Q4_K_M.gguf",
    },
    "pleias-rag-1b": {
        "path": MODELS_DIR / "Pleias-RAG-1B-Q4_K_M.gguf",
    },
    "gemma3-1b-q4km": {
        "path": MODELS_DIR / "gemma-3-1b-it-Q4_K_M.gguf",
    },
}


# ─── Data Loading ────────────────────────────────────────────────────────────

def load_qna() -> list[dict]:
    """Load the 20 Q&A pairs from Testing-Data/QnA.txt."""
    with open(QNA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["questions"]


def extract_pages(pdf_path: Path, page_range: str) -> str:
    """Extract text from specific page range (e.g., '35-36')."""
    import pdfplumber

    parts = page_range.split("-")
    start_page = int(parts[0])
    end_page = int(parts[-1]) if len(parts) > 1 else start_page

    text_parts = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page_num in range(start_page - 1, min(end_page, len(pdf.pages))):
            page = pdf.pages[page_num]
            text = page.extract_text() or ""
            text_parts.append(text)
            page.flush_cache()

    return "\n".join(text_parts)


# ─── Chat Messages Builder ─────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question based ONLY on the provided context "
    "from the novel Jane Eyre. Be concise — 1-3 sentences. "
    "If the context doesn't contain the answer, say so."
)


def build_messages(context: str, question: str) -> list[dict]:
    """Build chat messages for create_chat_completion(). Works with any model template."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]


# ─── Claude Code CLI Judge ──────────────────────────────────────────────────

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


def judge_with_claude_cli(question: str, expected: str, model_answer: str) -> dict:
    """Use `claude` CLI (Claude Code) to judge the answer. No API key needed."""

    prompt = JUDGE_PROMPT.format(
        question=question,
        expected=expected,
        model_answer=model_answer,
    )

    try:
        result = subprocess.run(
            ["claude", "-p", prompt, "--output-format", "text"],
            capture_output=True,
            text=True,
            timeout=60,
            encoding="utf-8",
        )

        response_text = result.stdout.strip()

        if result.returncode != 0:
            error_msg = result.stderr.strip() if result.stderr else "Unknown error"
            return {"verdict": "ERROR", "score": 0.0, "reasoning": f"CLI error: {error_msg[:200]}"}

        # Parse JSON from response (Claude may wrap it in markdown)
        # Try to extract JSON from the response
        json_str = response_text

        # Strip markdown code fences if present
        if "```" in json_str:
            import re
            match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', json_str, re.DOTALL)
            if match:
                json_str = match.group(1)

        # Try to find JSON object in the text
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
        # Fallback: try to extract verdict from plain text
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


def check_claude_cli() -> bool:
    """Check if claude CLI is available and working."""
    try:
        result = subprocess.run(
            ["claude", "-p", "Reply with just: OK", "--output-format", "text"],
            capture_output=True,
            text=True,
            timeout=30,
            encoding="utf-8",
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


# ─── Run Evaluation ──────────────────────────────────────────────────────────

def evaluate_model(
    model_name: str,
    model_path: Path,
    questions: list[dict],
    n_threads: int = 4,
    max_tokens: int = 150,
) -> dict:
    """Evaluate a single model on all questions."""
    from llama_cpp import Llama

    print(f"\n  Loading {model_name}...")
    with timer("model_load") as t_load:
        llm = Llama(
            model_path=str(model_path),
            n_ctx=4096,
            n_gpu_layers=0,  # CPU-only — target hardware has no GPU
            n_threads=n_threads,
            n_threads_batch=n_threads,
            flash_attn=True,
            verbose=False,
        )
    print(f"  Loaded in {t_load.duration_ms:.0f}ms | RAM: {get_memory_usage_mb():.0f}MB")

    results = []
    verdicts = {"CORRECT": 0, "PARTIAL": 0, "INCORRECT": 0, "ERROR": 0}

    for qi, qdata in enumerate(questions):
        question = qdata["question"]
        expected = qdata["answer"]
        page_range = qdata["source_page_range"]
        difficulty = qdata["difficulty"]

        # Step 1: Extract relevant pages from the novel
        with timer("extract_pages") as t_extract:
            context = extract_pages(NOVEL_PATH, page_range)

        # Truncate context if too long (~3000 chars ≈ 750 tokens)
        if len(context) > 3000:
            context = context[:3000]

        # Step 2: Get model answer
        messages = build_messages(context, question)
        with timer("llm_generate") as t_gen:
            output = llm.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.1,
                top_p=0.9,
            )

        model_answer = output["choices"][0]["message"]["content"].strip()
        usage = output.get("usage", {})

        # Step 3: Judge with Claude CLI
        print(f"    Q{qdata['id']:02d} judging...", end=" ", flush=True)
        with timer("claude_judge") as t_judge:
            judgment = judge_with_claude_cli(question, expected, model_answer)

        verdict = judgment["verdict"]
        verdicts[verdict] = verdicts.get(verdict, 0) + 1

        result = {
            "id": qdata["id"],
            "question": question,
            "expected_answer": expected,
            "model_answer": model_answer,
            "difficulty": difficulty,
            "page_range": page_range,
            "verdict": verdict,
            "score": judgment["score"],
            "reasoning": judgment["reasoning"],
            "extract_ms": round(t_extract.duration_ms, 1),
            "generate_ms": round(t_gen.duration_ms, 1),
            "judge_ms": round(t_judge.duration_ms, 1),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
        }
        results.append(result)

        # Progress
        icon = {"CORRECT": "+", "PARTIAL": "~", "INCORRECT": "X", "ERROR": "!"}[verdict]
        print(f"[{icon}] score={judgment['score']:.2f} | "
              f"{t_gen.duration_ms:6.0f}ms | {model_answer[:50]}...")

    # Cleanup
    del llm
    gc.collect()

    # Summary
    total = len(questions)
    correct = verdicts["CORRECT"]
    partial = verdicts["PARTIAL"]
    incorrect = verdicts["INCORRECT"]
    avg_score = sum(r["score"] for r in results) / len(results) if results else 0

    return {
        "model": model_name,
        "total_questions": total,
        "correct": correct,
        "partial": partial,
        "incorrect": incorrect,
        "error": verdicts["ERROR"],
        "accuracy_pct": round(correct / total * 100, 1),
        "accuracy_with_partial_pct": round((correct + partial * 0.5) / total * 100, 1),
        "avg_score": round(avg_score, 3),
        "avg_generate_ms": round(sum(r["generate_ms"] for r in results) / len(results), 0),
        "results": results,
        "by_difficulty": {
            diff: {
                "total": len([r for r in results if r["difficulty"] == diff]),
                "correct": len([r for r in results if r["difficulty"] == diff and r["verdict"] == "CORRECT"]),
                "avg_score": round(
                    sum(r["score"] for r in results if r["difficulty"] == diff)
                    / max(1, len([r for r in results if r["difficulty"] == diff])),
                    3
                ),
            }
            for diff in ["easy", "medium", "hard"]
        },
    }


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Experiment 6: Answer Quality (Claude CLI Judge)")
    parser.add_argument("--model", type=str, default=None,
                        help="Specific model key to test (e.g., qwen3-1.7b-q4km)")
    parser.add_argument("--all-models", action="store_true",
                        help="Test all available models")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=150)
    parser.add_argument("--skip-judge", action="store_true",
                        help="Skip Claude judging (just generate answers for manual review)")
    args = parser.parse_args()

    print("=" * 70)
    print("EXPERIMENT 6: ANSWER QUALITY (CLAUDE CODE CLI AS JUDGE)")
    print("=" * 70)

    # Check prerequisites
    if not NOVEL_PATH.exists():
        print(f"ERROR: Novel not found at {NOVEL_PATH}")
        sys.exit(1)
    if not QNA_PATH.exists():
        print(f"ERROR: QnA file not found at {QNA_PATH}")
        sys.exit(1)

    # Check Claude CLI
    if not args.skip_judge:
        print("\n  Checking Claude CLI...")
        if check_claude_cli():
            print("  Claude CLI: OK")
        else:
            print("  WARNING: Claude CLI not responding. Run with --skip-judge for manual review,")
            print("  or ensure `claude` is installed and authenticated.")
            response = input("  Continue without judging? (y/n): ").strip().lower()
            if response != "y":
                sys.exit(1)
            args.skip_judge = True

    # Load questions
    questions = load_qna()
    print(f"\n  {len(questions)} questions loaded from {QNA_PATH.name}")
    print(f"  Novel: {NOVEL_PATH.name}")

    # Determine which models to test
    if args.all_models:
        model_keys = list(MODEL_REGISTRY.keys())
    elif args.model:
        model_keys = [args.model]
    else:
        model_keys = [k for k, v in MODEL_REGISTRY.items() if v["path"].exists()]

    if not model_keys:
        print("\nERROR: No models specified or found.")
        print(f"Available keys: {list(MODEL_REGISTRY.keys())}")
        print(f"Models dir: {MODELS_DIR}")
        available = list(MODELS_DIR.glob("*.gguf")) if MODELS_DIR.exists() else []
        print(f"GGUF files found: {[f.name for f in available]}")
        sys.exit(1)

    # Run evaluation for each model
    all_model_results = []
    for model_key in model_keys:
        if model_key not in MODEL_REGISTRY:
            print(f"WARNING: Unknown model '{model_key}', skipping")
            continue

        info = MODEL_REGISTRY[model_key]
        if not info["path"].exists():
            print(f"SKIP: {model_key} not found at {info['path']}")
            continue

        print(f"\n{'='*70}")
        print(f"EVALUATING: {model_key}")
        print(f"{'='*70}")

        model_result = evaluate_model(
            model_name=model_key,
            model_path=info["path"],
            questions=questions,
            n_threads=args.threads,
            max_tokens=args.max_tokens,
        )
        all_model_results.append(model_result)

    # ─── Final Summary ───────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("FINAL RESULTS")
    print(f"{'='*70}")

    headers = ["Model", "Correct", "Partial", "Wrong", "Accuracy%", "Avg Score", "Avg ms"]
    rows = []
    for mr in all_model_results:
        rows.append([
            mr["model"],
            f"{mr['correct']}/{mr['total_questions']}",
            mr["partial"],
            mr["incorrect"],
            f"{mr['accuracy_pct']}%",
            f"{mr['avg_score']:.3f}",
            f"{mr['avg_generate_ms']:.0f}",
        ])
    print_table(headers, rows, "Model Quality Comparison")

    # Difficulty breakdown
    print(f"\n{'='*70}")
    print("BY DIFFICULTY")
    print(f"{'='*70}")

    for mr in all_model_results:
        print(f"\n  {mr['model']}:")
        for diff in ["easy", "medium", "hard"]:
            d = mr["by_difficulty"].get(diff, {})
            total = d.get("total", 0)
            correct = d.get("correct", 0)
            avg = d.get("avg_score", 0)
            print(f"    {diff:6s}: {correct}/{total} correct, avg score {avg:.3f}")

    # Best model
    if all_model_results:
        best = max(all_model_results, key=lambda m: m["avg_score"])
        print(f"\n  BEST MODEL: {best['model']} (avg score: {best['avg_score']:.3f}, "
              f"accuracy: {best['accuracy_pct']}%)")

    save_results("exp06_answer_quality", {
        "experiment": "exp06_answer_quality",
        "judge": "claude-code-cli",
        "novel": "jane-eyre-charlotte-bronte.pdf",
        "total_questions": len(questions),
        "models": all_model_results,
    })


if __name__ == "__main__":
    main()
