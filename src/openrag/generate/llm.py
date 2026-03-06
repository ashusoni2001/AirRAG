"""LLM provider abstraction and llama-cpp-python implementation."""
from __future__ import annotations

import re
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from openrag.config import LLMConfig


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Standardized LLM response."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_ms: float = 0.0


@runtime_checkable
class LLM(Protocol):
    """Protocol for LLM backends. Chat completion pattern."""

    def generate(
        self, messages: list[dict[str, str]], max_tokens: int = 40
    ) -> LLMResponse:
        """Generate a response from chat messages."""
        ...

    def unload(self) -> None:
        """Release model resources."""
        ...


class LlamaCppLLM:
    """llama-cpp-python implementation of the LLM protocol.

    Key optimization: built-in prefix matching. Consecutive calls with a common
    token prefix (e.g. same system prompt) automatically reuse KV-cache entries
    in-place — no external cache needed.

    NOTE: LlamaRAMCache is DISABLED. Each cached state is ~500MB (full KV dump
    for a 1B model). With 20 queries that's 10GB — impossible on 8GB hardware.
    The built-in prefix matching (separate from LlamaRAMCache) still works.
    Our semantic cache at the application layer handles repeated queries.
    """

    def __init__(self, config: LLMConfig, **_kwargs):
        from llama_cpp import Llama

        self._config = config
        self._llm = Llama(
            model_path=config.model_path,
            n_ctx=config.n_ctx,
            n_threads=config.n_threads,
            n_threads_batch=config.n_threads_batch,
            n_gpu_layers=config.n_gpu_layers,
            flash_attn=config.flash_attn,
            verbose=False,
            **config.extra_params,
        )
        # No LlamaRAMCache — each state is ~500MB, blows 8GB budget instantly.
        # Built-in prefix matching still works (compares self._input_ids).

    def generate(
        self, messages: list[dict[str, str]], max_tokens: int | None = None
    ) -> LLMResponse:
        max_tok = max_tokens or self._config.max_gen_tokens

        start = time.perf_counter()
        output = self._llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tok,
            temperature=self._config.temperature,
            top_p=self._config.top_p,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        usage = output.get("usage", {})
        text = output["choices"][0]["message"]["content"].strip()
        text = self._clean_response(text)

        return LLMResponse(
            text=text,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            total_ms=elapsed_ms,
        )

    def generate_stream(
        self, messages: list[dict[str, str]], max_tokens: int | None = None
    ) -> Iterator[str]:
        """Yield text tokens as they're generated.

        After the generator is exhausted, ``self.last_stream_response``
        holds the final ``LLMResponse`` with aggregated stats.
        """
        max_tok = max_tokens or self._config.max_gen_tokens

        start = time.perf_counter()
        stream = self._llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tok,
            temperature=self._config.temperature,
            top_p=self._config.top_p,
            stream=True,
        )

        full_text: list[str] = []
        completion_tokens = 0
        for chunk in stream:
            delta = chunk["choices"][0].get("delta", {})
            content = delta.get("content", "")
            if content:
                full_text.append(content)
                completion_tokens += 1  # approximate: 1 chunk ≈ 1 token
                yield content

        elapsed_ms = (time.perf_counter() - start) * 1000
        joined = self._clean_response("".join(full_text))
        self.last_stream_response = LLMResponse(
            text=joined,
            prompt_tokens=0,  # not available in streaming mode
            completion_tokens=completion_tokens,
            total_ms=elapsed_ms,
        )

    @staticmethod
    def _clean_response(text: str) -> str:
        """Remove model-specific artifacts from response text."""
        # Strip Qwen3's <think>...</think> blocks
        text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL)
        text = text.strip()
        return text

    def unload(self) -> None:
        if hasattr(self, "_llm"):
            del self._llm
            import gc

            gc.collect()
