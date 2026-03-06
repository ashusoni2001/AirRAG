"""Pipeline orchestrator. The single entry point for query processing."""
from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from openrag.config import OpenRAGConfig
from openrag.utils import check_memory_budget, get_memory_mb
from openrag.generate.cache import NoOpCache, SemanticCache, SQLiteSemanticCache
from openrag.generate.context import (
    ContextBuilder,
    FullChunksContext,
    KeySentencesContext,
)
from openrag.generate.llm import LLM, LlamaCppLLM
from openrag.index.embedder import Embedder, FastEmbedEmbedder
from openrag.index.indexer import Indexer
from openrag.retrieve.query_expander import KeywordQueryExpander, QueryExpander
from openrag.retrieve.reranker import FlashRankReranker, NoOpReranker, Reranker
from openrag.retrieve.retriever import HybridRetriever, Retriever
from openrag.store import Store
from openrag.types import Document, QueryResult


class Pipeline:
    """
    The OpenRAG pipeline. Encapsulates all components.

    Usage:
        config = OpenRAGConfig.from_toml("openrag.toml")
        with Pipeline(config) as p:
            p.ingest("path/to/document.pdf")
            result = p.query("What is the revenue?")
            print(result.answer)
    """

    def __init__(
        self,
        config: OpenRAGConfig,
        *,
        embedder: Embedder | None = None,
        retriever: Retriever | None = None,
        reranker: Reranker | None = None,
        llm: LLM | None = None,
        context_builder: ContextBuilder | None = None,
        cache: SemanticCache | None = None,
    ):
        self._config = config
        self._store = Store(config.db_path)

        # Components — lazily initialized in load(), or injected
        self._embedder = embedder
        self._retriever = retriever
        self._reranker = reranker
        self._llm = llm
        self._context_builder = context_builder  # resolved in load() from config
        self._cache = cache
        self._query_expander: QueryExpander | None = None
        self._indexer: Indexer | None = None
        self._loaded = False

    def load(self) -> None:
        """Load all components. Call once at startup."""
        if self._loaded:
            return

        # Store
        embedding_dim = 384  # default for bge-small-en-v1.5
        if self._embedder is not None:
            embedding_dim = self._embedder.dimension
        self._store.connect(embedding_dim=embedding_dim)

        # Embedder
        if self._embedder is None:
            self._embedder = FastEmbedEmbedder(
                model_name=self._config.embedder.model_name,
                cache_dir=self._config.embedder.cache_dir,
            )
            # Re-connect store with actual dimension if different
            actual_dim = self._embedder.dimension
            if actual_dim != embedding_dim:
                self._store.close()
                self._store.connect(embedding_dim=actual_dim)

        # Retriever
        if self._retriever is None:
            self._retriever = HybridRetriever(self._store, self._config.retriever)

        # Reranker
        if self._reranker is None:
            if self._config.reranker.enabled:
                self._reranker = FlashRankReranker(self._config.reranker.model_name)
            else:
                self._reranker = NoOpReranker()

        # LLM — enforce hardware profile thread limits
        if self._llm is None:
            hw = self._config.hardware
            llm_config = self._config.llm
            # Enforce max_threads from hardware profile
            if llm_config.n_threads > hw.max_threads:
                llm_config.n_threads = hw.max_threads
                llm_config.n_threads_batch = hw.max_threads
            self._llm = LlamaCppLLM(llm_config)

        # Query expander
        if self._query_expander is None and self._config.query_expansion.enabled:
            qe_config = self._config.query_expansion
            if qe_config.mode == "llm":
                self._query_expander = QueryExpander(
                    self._llm, max_variants=qe_config.max_variants
                )
            else:
                self._query_expander = KeywordQueryExpander()

        # Context builder — with token budget awareness
        if self._context_builder is None:
            strategy = self._config.context.strategy
            # Reserve tokens for system prompt (~100), query (~60), generation, overhead
            reserved_tokens = 300 + self._config.llm.max_gen_tokens
            available_tokens = self._config.llm.n_ctx - reserved_tokens
            max_context_chars = max(available_tokens * 3, 2000)  # ~3 chars/token (conservative)

            if strategy == "key_sentences":
                self._context_builder = KeySentencesContext(
                    max_sentences=self._config.context.max_sentences
                )
            else:
                self._context_builder = FullChunksContext(
                    max_context_chars=max_context_chars
                )

        # Cache — scoped by model path so switching models never returns stale answers
        if self._cache is None:
            if self._config.cache.enabled:
                model_id = Path(self._config.llm.model_path).name
                self._cache = SQLiteSemanticCache(
                    self._store,
                    threshold=self._config.cache.similarity_threshold,
                    max_entries=self._config.cache.max_entries,
                    model_id=model_id,
                )
            else:
                self._cache = NoOpCache()

        # Context Enricher (for contextual retrieval at indexing time)
        context_enricher = None
        if self._config.contextual_retrieval.enabled:
            from openrag.index.context_enricher import ContextEnricher

            cr_config = self._config.contextual_retrieval
            if cr_config.model_path:
                # Use a separate LLM for context generation (e.g., on dev GPU)
                from openrag.config import LLMConfig

                cr_llm_config = LLMConfig(
                    model_path=cr_config.model_path,
                    n_ctx=self._config.llm.n_ctx,
                    n_threads=self._config.llm.n_threads,
                    n_threads_batch=self._config.llm.n_threads_batch,
                    n_gpu_layers=cr_config.n_gpu_layers,
                    flash_attn=cr_config.n_gpu_layers != 0,
                    max_gen_tokens=cr_config.max_context_tokens,
                    temperature=0.1,
                )
                cr_llm = LlamaCppLLM(cr_llm_config)
            else:
                # Reuse the query LLM
                cr_llm = self._llm
            context_enricher = ContextEnricher(cr_llm, cr_config)

        # Indexer
        self._indexer = Indexer(self._config, self._store, self._embedder, context_enricher)

        self._loaded = True

        # Memory check after loading all models
        mem = check_memory_budget(
            self._config.hardware.ram_budget_mb, label="after load"
        )
        self._load_memory_mb = mem["current_mb"]
        if not mem["within_budget"]:
            import warnings
            warnings.warn(mem["warning"], ResourceWarning, stacklevel=2)

    def query(self, question: str) -> QueryResult:
        """
        Main query function. The complete RAG pipeline:

        1. Embed query
        2. Check semantic cache
        3. Retrieve (BM25 + Dense + RRF)
        4. Rerank
        5. Build context
        6. Generate (LLM)
        7. Store in cache
        8. Return result
        """
        assert self._loaded, "Call pipeline.load() before querying"
        assert self._embedder is not None
        assert self._retriever is not None
        assert self._reranker is not None
        assert self._llm is not None
        assert self._cache is not None

        timings: dict[str, float] = {}

        # Step 1: Embed query
        t0 = time.perf_counter()
        query_embedding = self._embedder.embed_query(question)
        timings["embed_query_ms"] = (time.perf_counter() - t0) * 1000

        # Step 2: Cache check
        t0 = time.perf_counter()
        cached = self._cache.lookup(query_embedding)
        timings["cache_lookup_ms"] = (time.perf_counter() - t0) * 1000

        if cached is not None:
            return QueryResult(
                answer=cached,
                chunks=[],
                timings=timings,
                from_cache=True,
            )

        # Step 2.5: Multi-query expansion
        if self._query_expander is not None:
            t0 = time.perf_counter()
            query_variants = self._query_expander.expand(question)
            timings["query_expansion_ms"] = (time.perf_counter() - t0) * 1000
        else:
            query_variants = [question]

        # Step 3: Retrieve (for each query variant, then merge)
        t0 = time.perf_counter()
        if len(query_variants) > 1:
            candidates = self._multi_retrieve(query_variants)
        else:
            candidates = self._retriever.retrieve(
                query=question,
                query_embedding=query_embedding,
                top_k=self._config.retriever.rerank_top_k,
            )
        timings["retrieve_ms"] = (time.perf_counter() - t0) * 1000

        # Step 4: Rerank
        t0 = time.perf_counter()
        reranked = self._reranker.rerank(
            query=question,
            chunks=candidates,
            top_k=self._config.retriever.final_top_k,
        )
        timings["rerank_ms"] = (time.perf_counter() - t0) * 1000

        # Step 4.5: Neighbor context expansion
        neighbor_window = self._config.context.neighbor_window
        if neighbor_window > 0:
            t0 = time.perf_counter()
            reranked = self._expand_with_neighbors(reranked, neighbor_window)
            timings["neighbor_expand_ms"] = (time.perf_counter() - t0) * 1000

        # Step 5: Build context
        t0 = time.perf_counter()
        context = self._context_builder.build(question, reranked)
        timings["build_context_ms"] = (time.perf_counter() - t0) * 1000

        # Step 6: Generate
        messages = self._build_messages(context, question)
        t0 = time.perf_counter()
        llm_response = self._llm.generate(messages, self._config.llm.max_gen_tokens)
        timings["llm_generate_ms"] = (time.perf_counter() - t0) * 1000

        # Step 7: Cache store
        self._cache.store(query_embedding, question, llm_response.text)

        # Step 8: Return
        timings["total_ms"] = sum(timings.values())
        timings["memory_mb"] = get_memory_mb()

        return QueryResult(
            answer=llm_response.text,
            chunks=reranked,
            timings=timings,
            from_cache=False,
            token_usage={
                "prompt_tokens": llm_response.prompt_tokens,
                "completion_tokens": llm_response.completion_tokens,
            },
        )

    def query_stream(self, question: str) -> Iterator[QueryResult]:
        """Streaming variant of query(). Yields partial QueryResults as tokens arrive.

        Retrieval runs fully first, then LLM tokens stream in. Each yield
        updates ``answer`` with the accumulated text so far. The final yield
        contains complete timings and token_usage.
        """
        assert self._loaded, "Call pipeline.load() before querying"
        assert self._embedder is not None
        assert self._retriever is not None
        assert self._reranker is not None
        assert self._llm is not None
        assert self._cache is not None

        timings: dict[str, float] = {}

        # Step 1: Embed query
        t0 = time.perf_counter()
        query_embedding = self._embedder.embed_query(question)
        timings["embed_query_ms"] = (time.perf_counter() - t0) * 1000

        # Step 2: Cache check
        t0 = time.perf_counter()
        cached = self._cache.lookup(query_embedding)
        timings["cache_lookup_ms"] = (time.perf_counter() - t0) * 1000

        if cached is not None:
            yield QueryResult(
                answer=cached,
                chunks=[],
                timings=timings,
                from_cache=True,
            )
            return

        # Step 2.5: Multi-query expansion
        if self._query_expander is not None:
            t0 = time.perf_counter()
            query_variants = self._query_expander.expand(question)
            timings["query_expansion_ms"] = (time.perf_counter() - t0) * 1000
        else:
            query_variants = [question]

        # Step 3: Retrieve
        t0 = time.perf_counter()
        if len(query_variants) > 1:
            candidates = self._multi_retrieve(query_variants)
        else:
            candidates = self._retriever.retrieve(
                query=question,
                query_embedding=query_embedding,
                top_k=self._config.retriever.rerank_top_k,
            )
        timings["retrieve_ms"] = (time.perf_counter() - t0) * 1000

        # Step 4: Rerank
        t0 = time.perf_counter()
        reranked = self._reranker.rerank(
            query=question,
            chunks=candidates,
            top_k=self._config.retriever.final_top_k,
        )
        timings["rerank_ms"] = (time.perf_counter() - t0) * 1000

        # Step 4.5: Neighbor context expansion
        neighbor_window = self._config.context.neighbor_window
        if neighbor_window > 0:
            t0 = time.perf_counter()
            reranked = self._expand_with_neighbors(reranked, neighbor_window)
            timings["neighbor_expand_ms"] = (time.perf_counter() - t0) * 1000

        # Step 5: Build context
        t0 = time.perf_counter()
        context = self._context_builder.build(question, reranked)
        timings["build_context_ms"] = (time.perf_counter() - t0) * 1000

        # Step 6: Stream LLM generation
        messages = self._build_messages(context, question)
        t0 = time.perf_counter()
        accumulated = []
        for token in self._llm.generate_stream(messages, self._config.llm.max_gen_tokens):
            accumulated.append(token)
            yield QueryResult(
                answer="".join(accumulated),
                chunks=reranked,
                timings=timings,
                from_cache=False,
            )
        timings["llm_generate_ms"] = (time.perf_counter() - t0) * 1000

        # Final result with complete stats
        llm_resp = self._llm.last_stream_response
        final_answer = llm_resp.text

        # Step 7: Cache store
        self._cache.store(query_embedding, question, final_answer)

        timings["total_ms"] = sum(timings.values())
        timings["memory_mb"] = get_memory_mb()

        yield QueryResult(
            answer=final_answer,
            chunks=reranked,
            timings=timings,
            from_cache=False,
            token_usage={
                "prompt_tokens": llm_resp.prompt_tokens,
                "completion_tokens": llm_resp.completion_tokens,
            },
        )

    def _build_messages(self, context: str, question: str) -> list[dict[str, str]]:
        """Build chat messages from system prompt + context + question."""
        return [
            {"role": "system", "content": self._config.llm.system_prompt},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ]

    def _expand_with_neighbors(
        self, chunks: list["RetrievedChunk"], window: int = 1
    ) -> list["RetrievedChunk"]:
        """Expand each retrieved chunk with its neighbors for fuller context.

        Merges neighbor text into the retrieved chunk's text, preserving
        order (before-chunk, chunk, after-chunk). Deduplicates neighbors
        that overlap with already-retrieved chunks.
        """
        from dataclasses import replace
        from openrag.types import Chunk, RetrievedChunk

        seen_ids = {rc.chunk.id for rc in chunks}
        expanded = []

        for rc in chunks:
            neighbors = self._store.get_neighbors(rc.chunk.id, window=window)
            before_texts = []
            after_texts = []

            for n in neighbors:
                if n.id in seen_ids:
                    continue  # skip duplicates
                if n.char_offset < rc.chunk.char_offset:
                    before_texts.append(n.text)
                else:
                    after_texts.append(n.text)

            # Build expanded text: [neighbors before] + [chunk] + [neighbors after]
            parts = before_texts + [rc.chunk.text] + after_texts
            expanded_text = "\n\n".join(parts)

            expanded_chunk = replace(rc.chunk, text=expanded_text)
            expanded.append(replace(rc, chunk=expanded_chunk))

        return expanded

    def _multi_retrieve(
        self, query_variants: list[str]
    ) -> list["RetrievedChunk"]:
        """Retrieve for each query variant, merge via RRF, return unified candidates."""
        from openrag.types import RetrievedChunk

        assert self._embedder is not None
        assert self._retriever is not None

        # Collect chunk IDs from each variant's retrieval
        all_id_lists: list[list[int]] = []
        all_chunks: dict[int, "Chunk"] = {}

        for variant in query_variants:
            var_embedding = self._embedder.embed_query(variant)
            results = self._retriever.retrieve(
                query=variant,
                query_embedding=var_embedding,
                top_k=self._config.retriever.rerank_top_k,
            )
            id_list = []
            for rc in results:
                id_list.append(rc.chunk.id)
                all_chunks[rc.chunk.id] = rc.chunk
            all_id_lists.append(id_list)

        # RRF fusion across all variants
        fused = HybridRetriever._rrf_fusion(all_id_lists, k=self._config.retriever.rrf_k)

        # Build unified candidate list
        top_k = self._config.retriever.rerank_top_k
        candidates = []
        for rank, (chunk_id, score) in enumerate(fused[:top_k]):
            if chunk_id in all_chunks:
                candidates.append(
                    RetrievedChunk(chunk=all_chunks[chunk_id], score=score, rank=rank)
                )
        return candidates

    # ── Ingestion ────────────────────────────────────────────────────────

    def ingest(self, path: str | Path) -> Document:
        """Index a document into the store."""
        assert self._loaded, "Call pipeline.load() before ingesting"
        assert self._indexer is not None
        return self._indexer.index_document(Path(path))

    def ingest_directory(
        self, dir_path: str | Path, extensions: tuple[str, ...] = (".pdf", ".docx")
    ) -> list[Document]:
        """Index all documents in a directory."""
        assert self._loaded, "Call pipeline.load() before ingesting"
        assert self._indexer is not None
        return self._indexer.index_directory(Path(dir_path), extensions)

    def list_documents(self) -> list[Document]:
        """List all indexed documents."""
        return self._store.list_documents()

    # ── Lifecycle ────────────────────────────────────────────────────────

    def unload(self) -> None:
        """Release all resources."""
        if self._llm and hasattr(self._llm, "unload"):
            self._llm.unload()
        self._store.close()
        self._loaded = False

    def __enter__(self) -> Pipeline:
        self.load()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.unload()
