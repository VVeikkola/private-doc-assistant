"""SQLite-specific behaviour: what the in-memory store cannot do (survive a restart).

The shared behaviour (add/contains/get, first record wins) is in tests/test_storage.py.
"""

from datetime import UTC, datetime, timedelta, timezone

import pytest

from doc_assistant.models import DocumentRecord, PageRecord
from doc_assistant.sqlite_store import SqliteDocumentStore

SHA_A = "a" * 64


def make_record(**overrides) -> DocumentRecord:
    fields = {
        "sha256": SHA_A,
        "original_filename": "vuokrasopimus.pdf",
        "size_bytes": 2048,
        "ingested_at": datetime(2026, 12, 15, 12, 0, tzinfo=UTC),
        "pages": [
            PageRecord(page_number=1, text="Vuokrasopimus", method="text_layer"),
            PageRecord(page_number=2, text="Irtisanomisaika 3 kk", method="text_layer"),
            PageRecord(page_number=3, text="", method="ocr"),
        ],
    }
    fields.update(overrides)
    return DocumentRecord(**fields)


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "docs.db"


def test_record_survives_reopening(db_path):
    record = make_record()
    with SqliteDocumentStore(db_path) as store:
        assert store.add(record) is True

    with SqliteDocumentStore(db_path) as store:  # "the program was restarted"
        assert store.contains(SHA_A)
        assert store.get(SHA_A) == record


def test_duplicate_is_refused_after_reopening(db_path):
    with SqliteDocumentStore(db_path) as store:
        store.add(make_record(original_filename="lasku.pdf"))

    with SqliteDocumentStore(db_path) as store:
        assert store.add(make_record(original_filename="lasku (1).pdf")) is False
        assert store.get(SHA_A).original_filename == "lasku.pdf"


def test_pages_come_back_in_order_with_method(db_path):
    with SqliteDocumentStore(db_path) as store:
        store.add(make_record())
        pages = store.get(SHA_A).pages

    assert [p.page_number for p in pages] == [1, 2, 3]
    assert [p.method for p in pages] == ["text_layer", "text_layer", "ocr"]
    assert pages[2].text == ""


def test_timezone_survives_the_round_trip(db_path):
    helsinki_winter = timezone(timedelta(hours=2))
    ingested = datetime(2026, 12, 15, 14, 0, tzinfo=helsinki_winter)
    with SqliteDocumentStore(db_path) as store:
        store.add(make_record(ingested_at=ingested))
        back = store.get(SHA_A).ingested_at

    assert back.tzinfo is not None
    assert back == ingested  # same instant
    assert back.utcoffset() == timedelta(hours=2)


def test_opening_twice_does_not_break_the_schema(db_path):
    SqliteDocumentStore(db_path).close()
    with SqliteDocumentStore(db_path) as store:
        assert not store.contains(SHA_A)


def test_duplicate_add_does_not_duplicate_pages(db_path):
    with SqliteDocumentStore(db_path) as store:
        store.add(make_record())
        store.add(make_record())
        assert len(store.get(SHA_A).pages) == 3
