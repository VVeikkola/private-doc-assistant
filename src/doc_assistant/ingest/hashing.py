"""Content-based document identity."""

import hashlib
from pathlib import Path

DEFAULT_CHUNK_SIZE = 1 << 20  # 1 MiB


def file_sha256(path: Path, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    """Return the SHA-256 of the file's raw bytes as 64 lowercase hex characters."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()
