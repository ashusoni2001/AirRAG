"""Standalone script to enrich existing chunks with contextual prefixes.

Usage:
    conda run -n openrag --live-stream python scripts/enrich_chunks.py
    conda run -n openrag --live-stream python scripts/enrich_chunks.py --dry-run --limit 5
    conda run -n openrag --live-stream python scripts/enrich_chunks.py --doc-id 1

Reads chunks from the database, generates contextual prefixes using the LLM,
and updates the chunk text in-place (storing raw_text for recovery).
After enrichment, re-embeds all updated chunks.
"""
import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from openrag.config import LLMConfig, OpenRAGConfig
from openrag.generate.llm import LlamaCppLLM
from openrag.index.context_enricher import ContextEnricher
from openrag.index.embedder import FastEmbedEmbedder
from openrag.store import Store
from openrag.types import Chunk

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description="Enrich chunks with contextual prefixes")
    parser.add_argument("--config", default=str(ROOT / "openrag.toml"))
    parser.add_argument("--db", default=None, help="Override DB path (default: from config or data/ui.db)")
    parser.add_argument("--model", default=None, help="Override model path for context generation")
    parser.add_argument("--gpu-layers", type=int, default=-1, help="GPU layers for context LLM (-1=all)")
    parser.add_argument("--doc-id", type=int, help="Only enrich chunks for this document")
    parser.add_argument("--dry-run", action="store_true", help="Generate but don't save")
    parser.add_argument("--limit", type=int, help="Only process first N chunks")
    parser.add_argument("--skip-reembed", action="store_true", help="Skip re-embedding after enrichment")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    config = OpenRAGConfig.from_toml(args.config)
    cr_config = config.contextual_retrieval

    # Determine DB path
    db_path = args.db or config.db_path
    if not Path(db_path).is_absolute():
        db_path = str(ROOT / db_path)

    # Determine model path
    model_path = args.model or cr_config.model_path or config.llm.model_path
    if not Path(model_path).is_absolute():
        model_path = str(ROOT / model_path)

    print(f"Database: {db_path}")
    print(f"Model: {model_path}")
    print(f"GPU layers: {args.gpu_layers}")
    print()

    # Load LLM
    log.info("Loading LLM for context generation...")
    llm_config = LLMConfig(
        model_path=model_path,
        n_ctx=config.llm.n_ctx,
        n_threads=config.llm.n_threads,
        n_threads_batch=config.llm.n_threads_batch,
        n_gpu_layers=args.gpu_layers,
        flash_attn=args.gpu_layers != 0,
        max_gen_tokens=cr_config.max_context_tokens,
        temperature=0.1,
    )
    llm = LlamaCppLLM(llm_config)
    enricher = ContextEnricher(llm, cr_config)

    # Load store
    store = Store(db_path)
    store.connect()

    # Get chunks to enrich
    if args.doc_id:
        rows = store.conn.execute(
            "SELECT id, text, source, char_offset, page_number FROM chunks WHERE doc_id = ? ORDER BY id",
            (args.doc_id,),
        ).fetchall()
    else:
        rows = store.conn.execute(
            "SELECT id, text, source, char_offset, page_number FROM chunks ORDER BY id",
        ).fetchall()

    chunks = [Chunk(id=r[0], text=r[1], source=r[2], char_offset=r[3], page_number=r[4]) for r in rows]

    if args.limit:
        chunks = chunks[:args.limit]

    print(f"Chunks to enrich: {len(chunks)}")
    print()

    if not chunks:
        print("No chunks found. Ingest a document first.")
        return

    # Enrich
    t0 = time.perf_counter()
    enriched = enricher.enrich(chunks)
    enrich_time = time.perf_counter() - t0

    if args.dry_run:
        print("\n=== DRY RUN — Preview (first 5 chunks) ===\n")
        for orig, new in zip(chunks[:5], enriched[:5]):
            print(f"{'='*70}")
            print(f"ORIGINAL (first 200 chars):\n  {orig.text[:200]}")
            print(f"\nENRICHED (first 400 chars):\n  {new.text[:400]}")
            print()
        print(f"Enrichment took {enrich_time:.1f}s for {len(chunks)} chunks")
        llm.unload()
        store.close()
        return

    # Update chunks in DB
    log.info("Saving enriched chunks to database...")
    for chunk in enriched:
        raw_text = chunk.metadata.get("raw_text", "")
        store.conn.execute(
            "UPDATE chunks SET text = ?, raw_text = ? WHERE id = ?",
            (chunk.text, raw_text, chunk.id),
        )
        # Update FTS5
        store.conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (chunk.id,))
        store.conn.execute(
            "INSERT INTO chunks_fts (rowid, text) VALUES (?, ?)",
            (chunk.id, chunk.text),
        )
    store.conn.commit()
    log.info("Chunks updated in database.")

    # Unload context LLM before loading embedder (save memory)
    llm.unload()

    # Re-embed chunks with enriched text
    if not args.skip_reembed:
        log.info("Re-embedding chunks with enriched text...")
        embedder = FastEmbedEmbedder(
            model_name=config.embedder.model_name,
            cache_dir=config.embedder.cache_dir,
        )

        # Delete old embeddings and re-insert
        chunk_ids = [c.id for c in enriched]
        texts = [c.text for c in enriched]

        # Delete existing embeddings
        for cid in chunk_ids:
            store.conn.execute("DELETE FROM vec_chunks WHERE rowid = ?", (cid,))
        store.conn.commit()

        # Re-embed in batches
        batch_size = 500
        for batch_start in range(0, len(texts), batch_size):
            batch_end = min(batch_start + batch_size, len(texts))
            batch_texts = texts[batch_start:batch_end]
            batch_ids = chunk_ids[batch_start:batch_end]
            embeddings = embedder.embed_texts(batch_texts)
            store.insert_embeddings(batch_ids, embeddings)
            log.info("Re-embedded batch %d-%d of %d", batch_start, batch_end, len(texts))

        log.info("Re-embedding complete.")

    store.close()

    print(f"\nDone! Enriched {len(enriched)} chunks in {enrich_time:.1f}s")
    if not args.skip_reembed:
        print("Embeddings updated.")
    else:
        print("WARNING: Embeddings NOT updated. Dense search uses old text. Run without --skip-reembed to fix.")


if __name__ == "__main__":
    main()
