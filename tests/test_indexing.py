"""Tests for the catch-up step that keeps the search index in step with the store."""

from datetime import UTC, datetime

from doc_assistant.indexing import IndexSummary, index_new_documents
from doc_assistant.keyword_index import KeywordIndex
from doc_assistant.models import DocumentRecord, PageRecord
from doc_assistant.storage import InMemoryDocumentStore


def make_record(sha_char: str, *page_texts: str) -> DocumentRecord:
    return DocumentRecord(
        sha256=sha_char * 64,
        original_filename=f"{sha_char}.pdf",
        size_bytes=100,
        ingested_at=datetime(2026, 12, 16, 12, 0, tzinfo=UTC),
        pages=[
            PageRecord(page_number=n, text=t, method="text_layer")
            for n, t in enumerate(page_texts, start=1)
        ],
    )


def test_indexes_every_stored_document(tmp_path):
    store = InMemoryDocumentStore()
    store.add(make_record("a", "Vuokrasopimus alkaa", "Irtisanomisaika kolme kuukautta"))
    store.add(make_record("b", "Lasku viitenumero 12345"))
    with KeywordIndex(tmp_path / "i.db") as index:
        assert index_new_documents(store, index) == IndexSummary(documents=2, chunks=3)
        hit = index.search("irtisanomisaika")[0]
        assert (hit.chunk.doc_sha256, hit.chunk.page_number) == ("a" * 64, 2)


def test_second_run_does_nothing(tmp_path):
    store = InMemoryDocumentStore()
    store.add(make_record("a", "Vuokrasopimus alkaa"))
    with KeywordIndex(tmp_path / "i.db") as index:
        index_new_documents(store, index)
        assert index_new_documents(store, index) == IndexSummary(documents=0, chunks=0)


def test_catches_up_documents_stored_before_the_index_existed(tmp_path):
    """The situation on the Mac: docs.db has documents, the index is new."""
    store = InMemoryDocumentStore()
    store.add(make_record("a", "Vuokrasopimus alkaa"))
    with KeywordIndex(tmp_path / "i.db") as index:
        index_new_documents(store, index)
    store.add(make_record("b", "Lasku viitenumero 12345"))  # stored, not yet indexed
    with KeywordIndex(tmp_path / "i.db") as index:
        assert index_new_documents(store, index) == IndexSummary(documents=1, chunks=1)


def test_document_without_text_gives_no_chunks(tmp_path):
    store = InMemoryDocumentStore()
    store.add(make_record("a", "", "   "))
    with KeywordIndex(tmp_path / "i.db") as index:
        assert index_new_documents(store, index) == IndexSummary(documents=0, chunks=0)
