"""KV-cache store for TurboRAG pre-computed states."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol, runtime_checkable


@runtime_checkable
class KVStore(Protocol):
    """Protocol for KV-cache storage backends."""

    def save_kv(self, chunk_id: int, model_hash: str, kv_data: bytes) -> None:
        """Save pre-computed KV-cache for a chunk."""
        ...

    def load_kv(self, chunk_id: int, model_hash: str) -> bytes | None:
        """Load KV-cache for a chunk. Returns None if not found or model mismatch."""
        ...

    def has_kv(self, chunk_id: int, model_hash: str) -> bool:
        """Check if KV-cache exists for this chunk+model combination."""
        ...


class FileKVStore:
    """File-based KV-cache storage. One file per chunk, organized by model hash.

    Layout: kv_dir/{model_hash}/{chunk_id}.kv
    Model hash ensures KV-caches are invalidated when the model changes.
    """

    def __init__(self, kv_dir: str | Path):
        self._kv_dir = Path(kv_dir)

    def save_kv(self, chunk_id: int, model_hash: str, kv_data: bytes) -> None:
        model_dir = self._kv_dir / model_hash
        model_dir.mkdir(parents=True, exist_ok=True)
        kv_path = model_dir / f"{chunk_id}.kv"
        kv_path.write_bytes(kv_data)

    def load_kv(self, chunk_id: int, model_hash: str) -> bytes | None:
        kv_path = self._kv_dir / model_hash / f"{chunk_id}.kv"
        if kv_path.exists():
            return kv_path.read_bytes()
        return None

    def has_kv(self, chunk_id: int, model_hash: str) -> bool:
        return (self._kv_dir / model_hash / f"{chunk_id}.kv").exists()


def compute_model_hash(model_path: str) -> str:
    """Compute a short hash of the model file for cache invalidation."""
    p = Path(model_path)
    if not p.exists():
        return "unknown"
    # Hash first 64KB + file size for speed (don't hash the entire 769MB file)
    h = hashlib.md5()
    h.update(str(p.stat().st_size).encode())
    with open(p, "rb") as f:
        h.update(f.read(65536))
    return h.hexdigest()[:12]
