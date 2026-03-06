#!/usr/bin/env python3
"""Download GGUF models from HuggingFace for OpenRAG.

Usage:
    # List all available models
    python scripts/download_model.py --list

    # Show what's downloaded vs missing
    python scripts/download_model.py --status

    # Download a specific model (recommended: llama-3.2-3b)
    python scripts/download_model.py llama-3.2-3b

    # Download multiple models
    python scripts/download_model.py llama-3.2-3b gemma-3-1b

    # Download all models
    python scripts/download_model.py --all

    # Custom models directory
    python scripts/download_model.py llama-3.2-3b --models-dir /opt/openrag/models

    # Also download embedding + reranker models (for air-gapped setup)
    python scripts/download_model.py llama-3.2-3b --with-embeddings
"""
import argparse
import sys
from pathlib import Path

# Allow running from repo root or scripts/
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from openrag.models import MODEL_REGISTRY, ModelInfo


def print_model_table(models: list[ModelInfo], models_dir: Path) -> None:
    """Print a formatted table of models."""
    header = f"{'Name':<20} {'Params':<7} {'Quant':<8} {'Size':<8} {'Status':<12} Description"
    print(header)
    print("-" * len(header))
    for m in models:
        path = models_dir / m.filename
        status = "DOWNLOADED" if path.exists() else "missing"
        size_str = f"{m.size_mb}MB"
        print(f"{m.name:<20} {m.params:<7} {m.quant:<8} {size_str:<8} {status:<12} {m.description}")


def download_model(model: ModelInfo, models_dir: Path) -> bool:
    """Download a single model. Returns True on success."""
    dest = models_dir / model.filename
    if dest.exists():
        print(f"  Already exists: {dest}")
        return True

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("ERROR: huggingface_hub not installed. Run: pip install huggingface_hub")
        return False

    print(f"  Downloading {model.filename} from {model.repo_id} (~{model.size_mb}MB)...")
    models_dir.mkdir(parents=True, exist_ok=True)

    try:
        downloaded_path = hf_hub_download(
            repo_id=model.repo_id,
            filename=model.filename,
            local_dir=str(models_dir),
            local_dir_use_symlinks=False,
        )
        print(f"  Saved to: {downloaded_path}")
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        return False


def download_embeddings(models_dir: Path) -> None:
    """Pre-download embedding and reranker models for air-gapped deployment."""
    print("\n--- Embedding Model (bge-small-en-v1.5) ---")
    try:
        from fastembed import TextEmbedding
        print("  Loading embedding model (downloads on first use)...")
        _ = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
        print("  Embedding model ready.")
    except Exception as e:
        print(f"  FAILED: {e}")

    print("\n--- Reranker Model (ms-marco-TinyBERT-L-2-v2) ---")
    try:
        from flashrank import Ranker
        print("  Loading reranker model (downloads on first use)...")
        _ = Ranker(model_name="ms-marco-TinyBERT-L-2-v2")
        print("  Reranker model ready.")
    except Exception as e:
        print(f"  FAILED: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Download GGUF models for OpenRAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --list                    Show all available models
  %(prog)s --status                  Show downloaded vs missing
  %(prog)s llama-3.2-3b             Download recommended model
  %(prog)s llama-3.2-3b gemma-3-1b  Download multiple models
  %(prog)s --all                     Download everything
  %(prog)s llama-3.2-3b --with-embeddings  Also pre-cache embedding/reranker
        """,
    )
    parser.add_argument(
        "models",
        nargs="*",
        help="Model name(s) to download (see --list for options)",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List all available models",
    )
    parser.add_argument(
        "--status", action="store_true",
        help="Show download status of all models",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Download all registered models",
    )
    parser.add_argument(
        "--models-dir", type=Path, default=ROOT / "models",
        help="Directory to store models (default: ./models)",
    )
    parser.add_argument(
        "--with-embeddings", action="store_true",
        help="Also download embedding and reranker models for air-gapped setup",
    )

    args = parser.parse_args()

    if args.list or args.status:
        all_models = list(MODEL_REGISTRY.values())
        print(f"\nOpenRAG Model Registry ({len(all_models)} models)\n")
        print_model_table(all_models, args.models_dir)

        # Show disk usage
        total_downloaded = sum(
            1 for m in all_models if (args.models_dir / m.filename).exists()
        )
        print(f"\n{total_downloaded}/{len(all_models)} models downloaded in {args.models_dir}")
        return

    # Determine which models to download
    if args.all:
        targets = list(MODEL_REGISTRY.values())
    elif args.models:
        targets = []
        for name in args.models:
            if name in MODEL_REGISTRY:
                targets.append(MODEL_REGISTRY[name])
            else:
                print(f"Unknown model: '{name}'")
                print(f"Available: {', '.join(MODEL_REGISTRY.keys())}")
                sys.exit(1)
    else:
        parser.print_help()
        print(f"\nAvailable models: {', '.join(MODEL_REGISTRY.keys())}")
        print("Recommended: python scripts/download_model.py llama-3.2-3b")
        sys.exit(0)

    # Download
    print(f"\nDownloading {len(targets)} model(s) to {args.models_dir}\n")
    results = []
    for model in targets:
        print(f"[{model.name}] {model.params} {model.quant} ({model.size_mb}MB)")
        ok = download_model(model, args.models_dir)
        results.append((model.name, ok))
        print()

    # Also download embeddings if requested
    if args.with_embeddings:
        download_embeddings(args.models_dir)

    # Summary
    print("\n--- Summary ---")
    for name, ok in results:
        status = "OK" if ok else "FAILED"
        print(f"  {name}: {status}")

    failed = sum(1 for _, ok in results if not ok)
    if failed:
        print(f"\n{failed} download(s) failed.")
        sys.exit(1)
    else:
        print(f"\nAll {len(results)} model(s) ready.")


if __name__ == "__main__":
    main()
