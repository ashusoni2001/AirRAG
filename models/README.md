# Model Downloads

Download these models on an internet-connected machine, then transfer to the target.

## LLM Models (GGUF)

### Qwen3-1.7B Q4_K_M
```bash
huggingface-cli download unsloth/Qwen3-1.7B-GGUF Qwen3-1.7B-Q4_K_M.gguf --local-dir models/
```

### Pleias-RAG-1B (unquantized GGUF)
```bash
huggingface-cli download PleIAs/Pleias-RAG-1B-GGUF Pleias-RAG-1B.gguf --local-dir models/
```

### Gemma-3-1B-IT Q4_K_M
```bash
huggingface-cli download unsloth/gemma-3-1b-it-GGUF gemma-3-1b-it-Q4_K_M.gguf --local-dir models/
```

## Embedding + Reranking Models

FastEmbed and FlashRank auto-download on first use. For air-gapped setup:
- FastEmbed cache: `~/.cache/fastembed/` (copy this folder to target)
- FlashRank cache: `models/flashrank/` (set via `cache_dir` parameter)
