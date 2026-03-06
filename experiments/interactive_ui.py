"""
Interactive Model Testing UI
==============================
Simple Gradio interface for manually testing GGUF models with RAG context.

Features:
  - Select any GGUF model from models/ folder
  - Load a PDF/DOCX for RAG context
  - Chat with the model (with or without RAG context)
  - See generation speed and token counts
  - Compare answers across models side-by-side

Usage:
  python -m experiments.interactive_ui
  python -m experiments.interactive_ui --port 7860
"""

import argparse
import json
import re
import time
from pathlib import Path

from experiments.common import ROOT_DIR, MODELS_DIR, TESTING_DIR

# Late imports — only when UI is launched
llm_instance = None
current_model_name = None
pdf_pages_cache: dict[str, list[str]] = {}


# ─── Model Management ───────────────────────────────────────────────────────

def get_available_models() -> list[str]:
    """Scan models/ directory for GGUF files."""
    if not MODELS_DIR.exists():
        return []
    return sorted([f.name for f in MODELS_DIR.glob("*.gguf")])


def load_model(model_name: str, n_threads: int = 4):
    """Load a GGUF model. Returns status message."""
    global llm_instance, current_model_name

    if not model_name:
        return "No model selected."

    model_path = MODELS_DIR / model_name
    if not model_path.exists():
        return f"Model not found: {model_path}"

    # Unload previous model
    if llm_instance is not None:
        del llm_instance
        llm_instance = None
        import gc
        gc.collect()

    try:
        from llama_cpp import Llama
        start = time.perf_counter()
        llm_instance = Llama(
            model_path=str(model_path),
            n_ctx=4096,
            n_gpu_layers=0,  # CPU-only — target hardware has no GPU
            n_threads=n_threads,
            n_threads_batch=n_threads,
            flash_attn=True,
            verbose=False,
        )
        elapsed = (time.perf_counter() - start) * 1000
        current_model_name = model_name
        return f"Loaded {model_name} in {elapsed:.0f}ms"
    except Exception as e:
        return f"Error loading model: {e}"


# ─── PDF Parsing ─────────────────────────────────────────────────────────────

def parse_pdf_pages(pdf_path: str) -> list[str]:
    """Parse PDF and return list of page texts (cached)."""
    if pdf_path in pdf_pages_cache:
        return pdf_pages_cache[pdf_path]

    import pdfplumber
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            pages.append(text)
            page.flush_cache()

    pdf_pages_cache[pdf_path] = pages
    return pages


def extract_context(pdf_path: str, page_range: str) -> str:
    """Extract text from page range (e.g. '35-36' or '100')."""
    pages = parse_pdf_pages(pdf_path)
    parts = page_range.strip().split("-")
    start = max(0, int(parts[0]) - 1)
    end = int(parts[-1]) if len(parts) > 1 else start + 1
    end = min(end, len(pages))

    return "\n".join(pages[start:end])


def search_pages(pdf_path: str, query: str, max_pages: int = 3) -> str:
    """Simple keyword search across PDF pages. Returns best matching pages."""
    pages = parse_pdf_pages(pdf_path)
    query_words = set(query.lower().split())

    scored = []
    for i, page_text in enumerate(pages):
        page_words = set(page_text.lower().split())
        overlap = len(query_words & page_words)
        if overlap > 0:
            scored.append((overlap, i, page_text))

    scored.sort(reverse=True)
    best_pages = scored[:max_pages]

    if not best_pages:
        return "(No relevant pages found)"

    parts = []
    for _, page_num, text in best_pages:
        parts.append(f"[Page {page_num + 1}]\n{text[:1500]}")
    return "\n\n".join(parts)


# ─── Chat Messages Builder ──────────────────────────────────────────────────

RAG_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question based ONLY on the provided context. "
    "Be concise — 1-2 sentences. "
    "If the context doesn't contain the answer, say \"I don't have enough information.\""
)

DIRECT_SYSTEM_PROMPT = "You are a helpful assistant. Be concise."


def build_rag_messages(context: str, question: str) -> list[dict]:
    """Build chat messages for RAG context."""
    return [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]


def build_direct_messages(question: str) -> list[dict]:
    """Build chat messages without RAG context (direct chat)."""
    return [
        {"role": "system", "content": DIRECT_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


# ─── Generation ─────────────────────────────────────────────────────────────

def generate_answer(
    question: str,
    context_source: str,
    pdf_file,
    page_range: str,
    max_tokens: int,
    temperature: float,
) -> str:
    """Generate an answer using the loaded model."""
    global llm_instance, current_model_name

    if llm_instance is None:
        return "No model loaded. Select a model and click 'Load Model' first."

    # Build context based on source selection
    if context_source == "No context (direct chat)":
        messages = build_direct_messages(question)
        context_info = "Direct chat (no RAG context)"
    elif context_source == "PDF page range" and pdf_file and page_range:
        context = extract_context(pdf_file.name if hasattr(pdf_file, 'name') else str(pdf_file), page_range)
        if len(context) > 3000:
            context = context[:3000]
        messages = build_rag_messages(context, question)
        context_info = f"Pages {page_range} ({len(context)} chars)"
    elif context_source == "PDF auto-search" and pdf_file:
        context = search_pages(pdf_file.name if hasattr(pdf_file, 'name') else str(pdf_file), question)
        if len(context) > 3000:
            context = context[:3000]
        messages = build_rag_messages(context, question)
        context_info = f"Auto-searched ({len(context)} chars)"
    elif context_source == "Jane Eyre (Testing-Data)":
        if TESTING_DIR.exists() and (TESTING_DIR / "jane-eyre-charlotte-bronte.pdf").exists():
            jane_path = str(TESTING_DIR / "jane-eyre-charlotte-bronte.pdf")
            if page_range:
                context = extract_context(jane_path, page_range)
            else:
                context = search_pages(jane_path, question)
            if len(context) > 3000:
                context = context[:3000]
            messages = build_rag_messages(context, question)
            context_info = f"Jane Eyre {'pages ' + page_range if page_range else 'auto-search'} ({len(context)} chars)"
        else:
            return "Jane Eyre PDF not found in Testing-Data/"
    else:
        messages = build_direct_messages(question)
        context_info = "No context"

    # Generate
    start = time.perf_counter()
    try:
        output = llm_instance.create_chat_completion(
            messages=messages,
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=0.9,
        )
    except Exception as e:
        return f"Generation error: {e}"
    elapsed_ms = (time.perf_counter() - start) * 1000

    answer = output["choices"][0]["message"]["content"].strip()
    usage = output.get("usage", {})
    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)
    tps = completion_tokens / (elapsed_ms / 1000) if elapsed_ms > 0 and completion_tokens > 0 else 0

    # Format response with metadata
    meta = (
        f"\n\n---\n"
        f"**Model:** {current_model_name}\n"
        f"**Context:** {context_info}\n"
        f"**Prompt tokens:** {prompt_tokens} | **Completion tokens:** {completion_tokens}\n"
        f"**Time:** {elapsed_ms:.0f}ms | **Speed:** {tps:.1f} tokens/sec"
    )

    return answer + meta


# ─── QnA Browser ─────────────────────────────────────────────────────────────

def load_qna_questions():
    """Load Q&A pairs for the dropdown."""
    qna_path = TESTING_DIR / "QnA.txt" if TESTING_DIR.exists() else None
    if qna_path and qna_path.exists():
        with open(qna_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {f"Q{q['id']}: {q['question'][:80]}...": q for q in data["questions"]}
    return {}


def select_qna(qna_label: str) -> tuple:
    """When a Q&A is selected, populate the fields."""
    qna_data = load_qna_questions()
    if qna_label in qna_data:
        q = qna_data[qna_label]
        return (
            q["question"],
            q["source_page_range"],
            f"**Expected Answer:**\n{q['answer']}\n\n**Difficulty:** {q['difficulty']} | **Pages:** {q['source_page_range']}",
        )
    return "", "", ""


# ─── Gradio UI ───────────────────────────────────────────────────────────────

def build_ui():
    """Build the Gradio interface."""
    import gradio as gr

    available_models = get_available_models()
    qna_questions = load_qna_questions()
    qna_labels = list(qna_questions.keys()) if qna_questions else []

    with gr.Blocks(title="OpenRAG Model Tester", theme=gr.themes.Soft()) as app:
        gr.Markdown("# OpenRAG Interactive Model Tester")
        gr.Markdown("Test GGUF models with RAG context from PDFs. Compare answers manually.")

        # ─── Model Selection ─────────────────────────────────────────────
        with gr.Row():
            with gr.Column(scale=3):
                model_dropdown = gr.Dropdown(
                    choices=available_models,
                    label="Select Model",
                    info="GGUF files from models/ directory",
                )
            with gr.Column(scale=1):
                threads_slider = gr.Slider(1, 8, value=4, step=1, label="Threads")
            with gr.Column(scale=1):
                load_btn = gr.Button("Load Model", variant="primary")
        model_status = gr.Textbox(label="Model Status", interactive=False)
        load_btn.click(load_model, inputs=[model_dropdown, threads_slider], outputs=model_status)

        gr.Markdown("---")

        # ─── Q&A Browser (Jane Eyre) ─────────────────────────────────────
        if qna_labels:
            with gr.Accordion("Jane Eyre Q&A Browser (20 prepared questions)", open=False):
                qna_dropdown = gr.Dropdown(
                    choices=qna_labels,
                    label="Select a prepared question",
                )
                expected_answer_box = gr.Markdown(label="Expected Answer")
                qna_dropdown.change(
                    select_qna,
                    inputs=qna_dropdown,
                    outputs=[
                        gr.Textbox(visible=False),  # question (fed to main input)
                        gr.Textbox(visible=False),  # page range
                        expected_answer_box,
                    ],
                )

        # ─── Chat Interface ──────────────────────────────────────────────
        with gr.Row():
            with gr.Column(scale=2):
                question_input = gr.Textbox(
                    label="Question",
                    placeholder="Type your question here...",
                    lines=2,
                )
                with gr.Row():
                    context_source = gr.Radio(
                        choices=[
                            "No context (direct chat)",
                            "Jane Eyre (Testing-Data)",
                            "PDF page range",
                            "PDF auto-search",
                        ],
                        value="Jane Eyre (Testing-Data)",
                        label="Context Source",
                    )
                with gr.Row():
                    pdf_upload = gr.File(label="Upload PDF (optional)", file_types=[".pdf"])
                    page_range_input = gr.Textbox(
                        label="Page Range (e.g., 35-36)",
                        placeholder="35-36",
                    )
                with gr.Row():
                    max_tokens_slider = gr.Slider(20, 300, value=150, step=10, label="Max Tokens")
                    temp_slider = gr.Slider(0.0, 1.0, value=0.1, step=0.05, label="Temperature")

                generate_btn = gr.Button("Generate Answer", variant="primary", size="lg")

            with gr.Column(scale=2):
                answer_output = gr.Markdown(label="Model Answer")

        generate_btn.click(
            generate_answer,
            inputs=[question_input, context_source, pdf_upload, page_range_input,
                    max_tokens_slider, temp_slider],
            outputs=answer_output,
        )

        # Connect Q&A browser to main input (if available)
        if qna_labels:
            def fill_from_qna(qna_label):
                qna_data = load_qna_questions()
                if qna_label in qna_data:
                    q = qna_data[qna_label]
                    expected = f"**Expected Answer:**\n{q['answer']}\n\n**Difficulty:** {q['difficulty']} | **Pages:** {q['source_page_range']}"
                    return q["question"], q["source_page_range"], expected
                return "", "", ""

            qna_dropdown.change(
                fill_from_qna,
                inputs=qna_dropdown,
                outputs=[question_input, page_range_input, expected_answer_box],
            )

        gr.Markdown("---")
        gr.Markdown(
            "**Tips:** "
            "1) Load a model first. "
            "2) For Jane Eyre questions, select from the Q&A browser and set page range. "
            "3) Compare models by loading different ones and asking the same question."
        )

    return app


def main():
    parser = argparse.ArgumentParser(description="Interactive Model Testing UI")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create public Gradio link")
    args = parser.parse_args()

    print("=" * 50)
    print("OpenRAG Interactive Model Tester")
    print("=" * 50)
    print(f"\nModels directory: {MODELS_DIR}")
    print(f"Available models: {get_available_models()}")
    print(f"Testing data: {TESTING_DIR}")
    print(f"\nLaunching UI on http://localhost:{args.port}")

    app = build_ui()
    app.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
