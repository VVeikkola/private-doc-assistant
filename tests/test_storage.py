"""Contract tests: every DocumentStore implementation must pass these.

The fixture is parametrised over implementations. When a SQLite store is added, it is
added to `params` and must pass the same tests unchanged.
"""

from datetime import UTC, datetime

import pytest

from doc_assistant.models import DocumentRecord, PageRecord
from doc_assistant.sqlite_store import SqliteDocumentStore
from doc_assistant.storage import InMemoryDocumentStore

SHA_A = "a" * 64
SHA_B = "b" * 64


def make_record(sha256: str = SHA_A, filename: str = "lasku.pdf") -> DocumentRecord:
    return DocumentRecord(
        sha256=sha256,
        original_filename=filename,
        size_bytes=100,
        ingested_at=datetime(2026, 12, 15, 12, 0, tzinfo=UTC),
        pages=[PageRecord(page_number=1, text="Lasku", method="text_layer")],
    )


def in_memory_store(tmp_path):
    return InMemoryDocumentStore()


def sqlite_store(tmp_path):
    return SqliteDocumentStore(tmp_path / "docs.db")


# Each entry is a factory: it gets a fresh temporary folder and returns an empty store.
# Every test below runs once per factory.
@pytest.fixture(params=[in_memory_store, sqlite_store], ids=lambda factory: factory.__name__)
def store(request, tmp_path):
    return request.param(tmp_path)


def test_empty_store(store):
    assert not store.contains(SHA_A)
    assert store.get(SHA_A) is None


def test_add_new_record(store):
    record = make_record()
    assert store.add(record) is True
    assert store.contains(SHA_A)
    assert store.get(SHA_A) == record


def test_adding_same_record_twice_is_a_no_op(store):
    record = make_record()
    store.add(record)
    assert store.add(record) is False
    assert store.get(SHA_A) == record


def test_first_record_wins_for_same_content(store):
    """Same bytes under another name ("lasku (1).pdf") must not overwrite the original."""
    store.add(make_record(filename="lasku.pdf"))
    assert store.add(make_record(filename="lasku (1).pdf")) is False
    assert store.get(SHA_A).original_filename == "lasku.pdf"


def test_different_content_is_stored_separately(store):
    assert store.add(make_record(SHA_A))
    assert store.add(make_record(SHA_B))
    assert store.contains(SHA_A)
    assert store.contains(SHA_B)


def test_contains_does_not_add(store):
    store.contains(SHA_A)
    assert store.get(SHA_A) is None


def test_hashes_of_empty_store(store):
    assert store.hashes() == []


def test_hashes_lists_each_document_once_oldest_first(store):
    store.add(make_record(SHA_B))
    store.add(make_record(SHA_A))
    store.add(make_record(SHA_B))  # duplicate: not listed twice
    assert store.hashes() == [SHA_B, SHA_A]
