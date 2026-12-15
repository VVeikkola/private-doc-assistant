"""Idempotency check: has this file's content been ingested before?"""

from pathlib import Path

from doc_assistant.ingest.hashing import file_sha256
from doc_assistant.storage import DocumentStore


def should_process(path: Path, store: DocumentStore) -> bool:
    """Return True if the file's content is not yet in ``store``.

    This is a question, not an action: it never changes the store. Call it before any
    expensive work (text extraction, OCR) so duplicates cost only one hash.
    """
    return not store.contains(file_sha256(path))
