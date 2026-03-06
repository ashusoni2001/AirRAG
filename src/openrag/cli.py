"""OpenRAG CLI — unified entry point for all commands."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def cmd_download(args: argparse.Namespace) -> None:
    """Handle 'download-model' subcommand."""
    from openrag.models import MODEL_REGISTRY, ModelInfo

    models_dir = Path(args.models_dir)

    # List / status
    if args.list or args.status:
        header = f"{'Name':<20} {'Params':<7} {'Quant':<8} {'Size':<8} {'Status':<12} Description"
        print(header)
        print("-" * len(header))
        for m in MODEL_REGISTRY.values():
            path = models_dir / m.filename
            status = "DOWNLOADED" if path.exists() else "missing"
            print(f"{m.name:<20} {m.params:<7} {m.quant:<8} {m.size_mb}MB{'':<{8-len(str(m.size_mb))-2}} {status:<12} {m.description}")
        total = sum(1 for m in MODEL_REGISTRY.values() if (models_dir / m.filename).exists())
        print(f"\n{total}/{len(MODEL_REGISTRY)} models downloaded in {models_dir}")
        return

    # Determine targets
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
        print(f"Available models: {', '.join(MODEL_REGISTRY.keys())}")
        print("Usage: openrag download-model llama-3.2-3b")
        return

    # Download
    from huggingface_hub import hf_hub_download

    print(f"\nDownloading {len(targets)} model(s) to {models_dir}\n")
    models_dir.mkdir(parents=True, exist_ok=True)

    for model in targets:
        dest = models_dir / model.filename
        if dest.exists():
            print(f"[{model.name}] Already exists: {dest}")
            continue
        print(f"[{model.name}] Downloading {model.filename} (~{model.size_mb}MB)...")
        try:
            hf_hub_download(
                repo_id=model.repo_id,
                filename=model.filename,
                local_dir=str(models_dir),
                local_dir_use_symlinks=False,
            )
            print(f"[{model.name}] Done.")
        except Exception as e:
            print(f"[{model.name}] FAILED: {e}")

    # Embeddings
    if args.with_embeddings:
        print("\nDownloading embedding model...")
        try:
            from fastembed import TextEmbedding
            TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
            print("Embedding model ready.")
        except Exception as e:
            print(f"Embedding download failed: {e}")

        print("Downloading reranker model...")
        try:
            from flashrank import Ranker
            Ranker(model_name="ms-marco-TinyBERT-L-2-v2")
            print("Reranker model ready.")
        except Exception as e:
            print(f"Reranker download failed: {e}")


def cmd_serve(args: argparse.Namespace) -> None:
    """Handle 'serve' subcommand (placeholder)."""
    print("API server not yet implemented. Use 'python ui.py' for Gradio UI.")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="openrag",
        description="OpenRAG — Offline RAG for constrained hardware",
    )
    sub = parser.add_subparsers(dest="command")

    # download-model
    dl = sub.add_parser("download-model", help="Download GGUF models from HuggingFace")
    dl.add_argument("models", nargs="*", help="Model name(s) to download")
    dl.add_argument("--list", action="store_true", help="List available models")
    dl.add_argument("--status", action="store_true", help="Show download status")
    dl.add_argument("--all", action="store_true", help="Download all models")
    dl.add_argument("--models-dir", default="models", help="Models directory (default: ./models)")
    dl.add_argument("--with-embeddings", action="store_true", help="Also download embedding/reranker models")

    # serve (placeholder)
    sub.add_parser("serve", help="Start the API server")

    args = parser.parse_args()

    if args.command == "download-model":
        cmd_download(args)
    elif args.command == "serve":
        cmd_serve(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
