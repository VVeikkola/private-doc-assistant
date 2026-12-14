from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from doc_assistant.models import DocumentRecord, PageRecord

SHA = "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03"


def error_types(exc_info) -> set[tuple[str, str]]:
    """{(field, error type)} from a pydantic ValidationError, e.g. {("sha256", "too_short")}."""
    return {(str(e["loc"][0]), e["type"]) for e in exc_info.value.errors()}


# --- PageRecord: the worked example (these pass already) -------------------------------


def test_page_record_valid():
    page = PageRecord(page_number=1, text="Lasku", method="text_layer")
    assert page.method == "text_layer"


@pytest.mark.parametrize(
    ("field", "value", "error_type"),
    [
        ("page_number", 0, "greater_than_equal"),
        ("method", "scan", "literal_error"),
    ],
)
def test_page_record_rejects(field, value, error_type):
    data = {"page_number": 1, "text": "x", "method": "ocr", field: value}
    with pytest.raises(ValidationError) as exc_info:
        PageRecord(**data)
    assert (field, error_type) in error_types(exc_info)


def test_page_record_rejects_unknown_field():
    with pytest.raises(ValidationError) as exc_info:
        PageRecord(page_number=1, text="x", method="ocr", page_nubmer=2)
    assert ("page_nubmer", "extra_forbidden") in error_types(exc_info)


# --- DocumentRecord: your task ----------------------------------------------------------


def valid_data(**overrides):
    data = {
        "sha256": SHA,
        "original_filename": "lasku.pdf",
        "size_bytes": 1234,
        "ingested_at": datetime(2026, 12, 14, 12, 0, tzinfo=UTC),
        "pages": [PageRecord(page_number=1, text="Lasku", method="text_layer")],
    }
    return data | overrides


def test_valid_record():
    record = DocumentRecord(**valid_data())
    assert record.sha256 == SHA
    assert record.original_filename == "lasku.pdf"
    assert record.size_bytes == 1234
    assert record.ingested_at.tzinfo is not None
    assert record.pages[0].page_number == 1


def test_empty_file_is_allowed():
    assert DocumentRecord(**valid_data(size_bytes=0)).size_bytes == 0


@pytest.mark.parametrize(
    ("field", "value", "error_type"),
    [
        ("sha256", SHA.upper(), "string_pattern_mismatch"),
        ("sha256", SHA[:-1], "string_pattern_mismatch"),
        ("sha256", SHA + "0", "string_pattern_mismatch"),
        ("original_filename", "", "string_too_short"),
        ("size_bytes", -1, "greater_than_equal"),
        ("ingested_at", datetime(2026, 12, 14, 12, 0), "timezone_aware"),
        ("pages", [], "too_short"),
    ],
    ids=[
        "sha-uppercase",
        "sha-too-short",
        "sha-too-long",
        "empty-filename",
        "negative-size",
        "naive-datetime",
        "no-pages",
    ],
)
def test_invalid_record_is_rejected(field, value, error_type):
    with pytest.raises(ValidationError) as exc_info:
        DocumentRecord(**valid_data(**{field: value}))
    assert (field, error_type) in error_types(exc_info)


def test_record_is_frozen():
    record = DocumentRecord(**valid_data())
    with pytest.raises(ValidationError) as exc_info:
        record.size_bytes = 0
    assert ("size_bytes", "frozen_instance") in error_types(exc_info)


def test_json_round_trip():
    record = DocumentRecord(**valid_data())
    assert DocumentRecord.model_validate_json(record.model_dump_json()) == record
