# Model Downloads

Use the download script to fetch models from HuggingFace:

```bash
# List all available models
python scripts/download_model.py --list

# Show what's downloaded vs missing
python scripts/download_model.py --status

# Download recommended model (Llama 3.2 3B — best quality for 8GB hardware)
python scripts/download_model.py llama-3.2-3b

# Download a lighter model (Gemma 3 1B — fastest)
python scripts/download_model.py gemma-3-1b

# Download multiple models
python scripts/download_model.py llama-3.2-3b gemma-3-1b qwen3-1.7b

# Download everything
python scripts/download_model.py --all

# Also pre-cache embedding + reranker models (required for air-gapped deployment)
python scripts/download_model.py llama-3.2-3b --with-embeddings
```

## Available Models

| Name | Params | Quant | Size | Notes |
|------|--------|-------|------|-------|
| `llama-3.2-3b` | 3B | Q4_K_M | ~2.0 GB | **Recommended.** Best quality for RAG. |
| `llama-3.2-1b` | 1B | Q4_K_M | ~776 MB | Fastest Llama variant. |
| `gemma-3-1b` | 1B | Q4_K_M | ~769 MB | Good speed/quality balance. |
| `qwen3-1.7b` | 1.7B | Q4_K_M | ~1.1 GB | Has thinking mode. |
| `qwen3-4b` | 4B | Q4_K_M | ~2.6 GB | Tight on 8GB hardware. |
| `pleias-rag-1b` | 1B | F16 | ~2.3 GB | Purpose-built for RAG. Unquantized. |
| `pleias-rag-1b-q4` | 1B | Q4_K_M | ~700 MB | Quantized Pleias-RAG. |

## Air-Gapped Deployment

For machines without internet:

1. On an internet-connected machine:
   ```bash
   python scripts/download_model.py llama-3.2-3b --with-embeddings
   ```

2. Copy these to the target machine:
   - `models/` directory (GGUF files)
   - `~/.cache/fastembed/` (embedding model cache)
   - FlashRank cache directory (auto-downloaded on first use)

## Embedding + Reranker Models

These auto-download on first use. For air-gapped setup, use `--with-embeddings` flag
or manually trigger download:

```python
from fastembed import TextEmbedding
TextEmbedding(model_name="BAAI/bge-small-en-v1.5")  # downloads to ~/.cache/fastembed/

from flashrank import Ranker
Ranker(model_name="ms-marco-TinyBERT-L-2-v2")  # downloads to local cache
```
