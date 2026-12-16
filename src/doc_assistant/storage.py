"""Document storage behind an interface (planning/decisions.md D-002, D-020).

The rest of the code depends only on the `DocumentStore` protocol. Today there is an
in-memory implementation; a SQLite implementation will satisfy the same protocol and pass
the same contract tests (tests/test_storage.py).
"""

from typing import Protocol

from doc_assistant.models import DocumentRecord


class DocumentStore(Protocol):
    """Where ingested documents are kept. Identity = the record's sha256."""

    def contains(self, sha256: str) -> bool:
        """Return True if a document with this content hash is stored."""
        ...

    def add(self, record: DocumentRecord) -> bool:
        """Store ``record`` if its sha256 is new.

        Returns True if the record was stored, False if a document with the same sha256
        already existed. In that case nothing changes: the first record stays (idempotent).
        """
        ...

    def get(self, sha256: str) -> DocumentRecord | None:
        """Return the stored record, or None if there is none."""
        ...

    def hashes(self) -> list[str]:
        """Return the sha256 of every stored document, oldest first."""
        ...


class InMemoryDocumentStore:
    """DocumentStore that keeps records in a dict. Forgets everything when the program ends."""

    def __init__(self) -> None:
        self._records: dict[str, DocumentRecord] = {}

    def __len__(self) -> int:
        return len(self._records)

    def get(self, sha256: str) -> DocumentRecord | None:
        return self._records.get(sha256)

    def contains(self, sha256: str) -> bool:
        return sha256 in self._records

    def hashes(self) -> list[str]:
        return list(self._records)  # dicts keep insertion order

    def add(self, record: DocumentRecord) -> bool:
        if self.contains(record.sha256):
            return False
        self._records[record.sha256] = record
        return True
