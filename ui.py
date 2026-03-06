"""OpenRAG Interactive UI — test the full pipeline via Gradio.

Usage:
    conda run -n openrag --live-stream python ui.py
    conda run -n openrag --live-stream python ui.py --port 7861
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
TESTING_DIR = ROOT / "Testing-Data"
QNA_PATH = TESTING_DIR / "QnA.txt"

# ─── State ─────────────────────────────────────────────────────────────────

pipeline = None
current_config = None
ingested_docs: list[str] = []


def get_available_models() -> list[str]:
    if not MODELS_DIR.exists():
        return []
    return sorted([f.name for f in MODELS_DIR.glob("*.gguf")])


def get_qna_pairs() -> dict:
    if QNA_PATH.exists():
        data = json.loads(QNA_PATH.read_text(encoding="utf-8"))
        return {f"Q{q['id']:02d} [{q['difficulty']}] {q['question'][:70]}...": q
                for q in data["questions"]}
    return {}


# ─── Pipeline Control ─────────────────────────────────────────────────────

def load_pipeline(model_name: str, n_ctx: int, max_tokens: int, temperature: float, gpu_layers: int):
    global pipeline, current_config, ingested_docs

    if not model_name:
        return "Select a model first.", ""

    # Unload previous
    if pipeline is not None:
        pipeline.unload()
        pipeline = None
        gc.collect()
        ingested_docs = []

    from openrag.config import OpenRAGConfig
    from openrag.pipeline import Pipeline

    config = OpenRAGConfig.from_toml(str(ROOT / "openrag.toml"))
    config.llm.model_path = str(ROOT / "models" / model_name)
    config.llm.n_ctx = int(n_ctx)
    config.llm.max_gen_tokens = int(max_tokens)
    config.llm.temperature = float(temperature)
    config.llm.n_gpu_layers = int(gpu_layers)
    # Enable flash attention when using GPU
    config.llm.flash_attn = gpu_layers != 0
    # Shared DB — cache is now scoped by model_id, safe to share
    db_path = ROOT / "data" / "ui.db"
    config.db_path = str(db_path)
    current_config = config
    ingested_docs = []

    try:
        t0 = time.perf_counter()
        pipeline = Pipeline(config)
        pipeline.load()
        load_ms = (time.perf_counter() - t0) * 1000

        from openrag.utils import get_memory_mb
        mem = get_memory_mb()

        status = (f"Loaded **{model_name}** in {load_ms:.0f}ms | "
                  f"RSS: {mem:.0f}MB | ctx: {n_ctx} | max_tokens: {max_tokens}")

        # Check for existing docs
        docs = pipeline.list_documents()
        if docs:
            ingested_docs = [d.filename for d in docs]
            doc_list = "\n".join(f"  - {d.filename} ({d.num_chunks} chunks)" for d in docs)
            status += f"\n\nPreviously indexed documents:\n{doc_list}"

        return status, f"Pipeline ready. {len(docs)} document(s) indexed."
    except Exception as e:
        return f"Error: {e}", ""


def ingest_document(file_obj):
    global ingested_docs

    if pipeline is None:
        return "Load a model first."

    if file_obj is None:
        return "No file selected."

    file_path = file_obj.name if hasattr(file_obj, "name") else str(file_obj)
    filename = Path(file_path).name

    if filename in ingested_docs:
        return f"'{filename}' already indexed. Query away!"

    try:
        t0 = time.perf_counter()
        doc = pipeline.ingest(file_path)
        elapsed = (time.perf_counter() - t0) * 1000
        ingested_docs.append(filename)

        from openrag.utils import get_memory_mb
        mem = get_memory_mb()

        return (f"Indexed **{doc.filename}** | "
                f"{doc.num_pages} pages, {doc.num_chunks} chunks | "
                f"{elapsed / 1000:.1f}s | RSS: {mem:.0f}MB")
    except Exception as e:
        return f"Ingest error: {e}"


def ingest_jane_eyre():
    jane_path = TESTING_DIR / "jane-eyre-charlotte-bronte.pdf"
    if not jane_path.exists():
        return "Jane Eyre PDF not found in Testing-Data/"

    if pipeline is None:
        return "Load a model first."

    if "jane-eyre-charlotte-bronte.pdf" in ingested_docs:
        return "Jane Eyre already indexed. Query away!"

    class FakeFile:
        def __init__(self, path):
            self.name = str(path)

    return ingest_document(FakeFile(jane_path))


# ─── Query ─────────────────────────────────────────────────────────────────

def _format_result(result, show_chunks: bool) -> tuple[str, str]:
    """Format a QueryResult into markdown strings for answer and chunks."""
    t = result.timings
    answer = result.answer

    meta_parts = []
    if result.from_cache:
        meta_parts.append("**[CACHE HIT]**")
    meta_parts.append(f"**Total:** {t.get('total_ms', 0):.0f}ms")
    meta_parts.append(f"**LLM:** {t.get('llm_generate_ms', 0):.0f}ms")

    if result.token_usage:
        pt = result.token_usage.get("prompt_tokens", 0)
        ct = result.token_usage.get("completion_tokens", 0)
        llm_s = t.get("llm_generate_ms", 1) / 1000
        tps = ct / llm_s if llm_s > 0 and ct > 0 else 0
        meta_parts.append(f"**Tokens:** {pt}p/{ct}c")
        meta_parts.append(f"**Speed:** {tps:.1f} t/s")

    meta_parts.append(f"**Mem:** {t.get('memory_mb', 0):.0f}MB")

    timing_parts = [
        f"Embed: {t.get('embed_query_ms', 0):.0f}ms",
        f"Cache: {t.get('cache_lookup_ms', 0):.0f}ms",
    ]
    if "query_expansion_ms" in t:
        timing_parts.append(f"QueryExpand: {t['query_expansion_ms']:.0f}ms")
    timing_parts.append(f"Retrieve: {t.get('retrieve_ms', 0):.0f}ms")
    timing_parts.append(f"Rerank: {t.get('rerank_ms', 0):.0f}ms")
    if "neighbor_expand_ms" in t:
        timing_parts.append(f"Neighbors: {t['neighbor_expand_ms']:.0f}ms")
    timing_parts.append(f"Context: {t.get('build_context_ms', 0):.0f}ms")
    timing_parts.append(f"LLM: {t.get('llm_generate_ms', 0):.0f}ms")
    timing_detail = " | ".join(timing_parts)

    output = f"### Answer\n\n{answer}\n\n---\n{' | '.join(meta_parts)}\n\n{timing_detail}"

    chunks_text = ""
    if show_chunks and result.chunks:
        chunks_parts = []
        for i, rc in enumerate(result.chunks):
            chunks_parts.append(
                f"**Chunk {i + 1}** (score: {rc.score:.4f}, "
                f"source: {rc.chunk.source})\n"
                f"```\n{rc.chunk.text[:300]}...\n```"
            )
        chunks_text = "\n\n".join(chunks_parts)

    return output, chunks_text


def query_pipeline(question: str, show_chunks: bool):
    """Streaming query — yields partial answers as tokens arrive."""
    if pipeline is None:
        yield "Load a model and ingest a document first.", ""
        return

    if not question.strip():
        yield "Enter a question.", ""
        return

    if not ingested_docs:
        yield "No documents indexed. Ingest a document first.", ""
        return

    try:
        print(f"[QUERY] '{question[:50]}...' | docs={ingested_docs} | cache={current_config.cache.enabled}")

        final_result = None
        for result in pipeline.query_stream(question):
            final_result = result
            # During streaming, show partial answer without full timings
            if "llm_generate_ms" not in result.timings:
                yield f"### Answer\n\n{result.answer}...", ""
            else:
                # Final result with complete timings
                output, chunks_text = _format_result(result, show_chunks)
                yield output, chunks_text

        if final_result:
            t = final_result.timings
            print(f"[RESULT] answer='{final_result.answer[:50]}...' | from_cache={final_result.from_cache} | "
                  f"chunks={len(final_result.chunks)} | total={t.get('total_ms', 0):.0f}ms")

    except Exception as e:
        yield f"Query error: {e}", ""


# ─── Gradio UI ─────────────────────────────────────────────────────────────

def build_ui():
    import gradio as gr

    models = get_available_models()
    qna_data = get_qna_pairs()
    qna_labels = list(qna_data.keys()) if qna_data else []

    with gr.Blocks(title="OpenRAG") as app:
        gr.Markdown("# OpenRAG — Interactive Testing")
        gr.Markdown("Full pipeline: Ingest → BM25+Dense Retrieve → FlashRank Rerank → LLM Generate")

        # ── Model + Config ────────────────────────────────────────
        with gr.Row():
            with gr.Column(scale=2):
                model_dd = gr.Dropdown(
                    choices=models,
                    value=models[0] if models else None,
                    label="Model (GGUF)",
                )
            with gr.Column(scale=1):
                n_ctx_sl = gr.Slider(512, 16384, value=8192, step=256, label="Context Window")
            with gr.Column(scale=1):
                max_tok_sl = gr.Slider(10, 500, value=150, step=10, label="Max Gen Tokens")
            with gr.Column(scale=1):
                temp_sl = gr.Slider(0.0, 1.0, value=0.1, step=0.05, label="Temperature")
            with gr.Column(scale=1):
                gpu_sl = gr.Slider(-1, 50, value=-1, step=1, label="GPU Layers (-1=all)")

        with gr.Row():
            load_btn = gr.Button("Load Model", variant="primary")
            model_status = gr.Textbox(label="Status", interactive=False, lines=2)
        pipeline_status = gr.Textbox(label="Pipeline", interactive=False, lines=1)

        load_btn.click(
            load_pipeline,
            inputs=[model_dd, n_ctx_sl, max_tok_sl, temp_sl, gpu_sl],
            outputs=[model_status, pipeline_status],
        )

        gr.Markdown("---")

        # ── Document Ingestion ────────────────────────────────────
        with gr.Row():
            with gr.Column(scale=2):
                file_upload = gr.File(label="Upload PDF/DOCX", file_types=[".pdf", ".docx"])
                ingest_btn = gr.Button("Ingest Document")
            with gr.Column(scale=1):
                jane_btn = gr.Button("Ingest Jane Eyre (813 pages)", variant="secondary")
            with gr.Column(scale=2):
                ingest_status = gr.Textbox(label="Ingest Status", interactive=False, lines=2)

        ingest_btn.click(ingest_document, inputs=[file_upload], outputs=[ingest_status])
        jane_btn.click(ingest_jane_eyre, outputs=[ingest_status])

        gr.Markdown("---")

        # ── Query ─────────────────────────────────────────────────
        with gr.Row():
            with gr.Column(scale=3):
                question_box = gr.Textbox(
                    label="Question",
                    placeholder="Ask anything about the ingested document(s)...",
                    lines=2,
                )
                with gr.Row():
                    query_btn = gr.Button("Ask", variant="primary", size="lg")
                    show_chunks_cb = gr.Checkbox(label="Show Retrieved Chunks", value=True)

            with gr.Column(scale=3):
                answer_box = gr.Markdown(label="Answer")
                chunks_box = gr.Markdown(label="Retrieved Chunks")

        query_btn.click(
            query_pipeline,
            inputs=[question_box, show_chunks_cb],
            outputs=[answer_box, chunks_box],
        )

        # also allow Enter key
        question_box.submit(
            query_pipeline,
            inputs=[question_box, show_chunks_cb],
            outputs=[answer_box, chunks_box],
        )

        gr.Markdown("---")

        # ── QnA Browser ──────────────────────────────────────────
        if qna_labels:
            with gr.Accordion("Jane Eyre QnA Browser (20 prepared questions)", open=False):
                qna_dd = gr.Dropdown(choices=qna_labels, label="Select Question")
                expected_box = gr.Markdown(label="Expected Answer")

                def fill_qna(label):
                    if label in qna_data:
                        q = qna_data[label]
                        return (
                            q["question"],
                            f"**Expected:** {q['answer']}\n\n"
                            f"**Difficulty:** {q['difficulty']} | "
                            f"**Pages:** {q['source_page_range']}",
                        )
                    return "", ""

                qna_dd.change(fill_qna, inputs=[qna_dd], outputs=[question_box, expected_box])

    return app


def main():
    parser = argparse.ArgumentParser(description="OpenRAG Interactive UI")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    print("=" * 50)
    print("  OpenRAG Interactive UI")
    print("=" * 50)
    print(f"Models: {get_available_models()}")
    print(f"Launching on http://localhost:{args.port}")

    app = build_ui()
    app.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
