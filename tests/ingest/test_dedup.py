from datetime import UTC, datetime

import pytest

from doc_assistant.ingest.dedup import should_process
from doc_assistant.ingest.hashing import file_sha256
from doc_assistant.models import DocumentRecord, PageRecord
from doc_assistant.storage import InMemoryDocumentStore


@pytest.fixture
def store():
    return InMemoryDocumentStore()


@pytest.fixture
def invoice(tmp_path):
    path = tmp_path / "lasku.pdf"
    path.write_bytes(b"%PDF-1.7 fake invoice bytes")
    return path


def ingested(path) -> DocumentRecord:
    """A record as if `path` had been ingested."""
    return DocumentRecord(
        sha256=file_sha256(path),
        original_filename=path.name,
        size_bytes=path.stat().st_size,
        ingested_at=datetime(2026, 12, 15, 12, 0, tzinfo=UTC),
        pages=[PageRecord(page_number=1, text="Lasku", method="text_layer")],
    )


def test_new_file_should_be_processed(invoice, store):
    assert should_process(invoice, store)


def test_ingested_file_should_not_be_processed_again(invoice, store):
    store.add(ingested(invoice))
    assert not should_process(invoice, store)


def test_same_bytes_under_another_name_is_a_duplicate(invoice, store, tmp_path):
    store.add(ingested(invoice))
    copy = tmp_path / "lasku (1).pdf"
    copy.write_bytes(invoice.read_bytes())
    assert not should_process(copy, store)


def test_changed_content_is_processed(invoice, store, tmp_path):
    store.add(ingested(invoice))
    changed = tmp_path / "lasku.pdf.new"
    changed.write_bytes(invoice.read_bytes() + b"!")
    assert should_process(changed, store)


def test_should_process_does_not_change_the_store(invoice, store):
    assert should_process(invoice, store)
    assert should_process(invoice, store)  # asking twice: still new
    assert len(store) == 0
