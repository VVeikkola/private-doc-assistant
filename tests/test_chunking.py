"""Tests for the Chunk model and the chunker."""

from datetime import UTC, datetime
from itertools import pairwise

import pytest
from pydantic import ValidationError

from doc_assistant.chunking import DEFAULT_SIZE, chunk_document, split_words
from doc_assistant.ingest.hashing import file_sha256
from doc_assistant.ingest.pdf_text import extract_pages
from doc_assistant.models import Chunk, DocumentRecord, PageRecord

SHA = "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03"


def words(n: int) -> str:
    """'w0 w1 w2 ...': numbered words make chunk boundaries easy to read in failures."""
    return " ".join(f"w{i}" for i in range(n))


def error_types(exc_info) -> set[tuple[str, str]]:
    return {(str(e["loc"][0]), e["type"]) for e in exc_info.value.errors()}


def valid_chunk(**overrides) -> dict:
    fields = {"doc_sha256": SHA, "page_number": 1, "chunk_index": 0, "text": "Vuokrasopimus"}
    fields.update(overrides)
    return fields


# --- Chunk model -----------------------------------------------------------------------


def test_valid_chunk_and_its_id():
    chunk = Chunk(**valid_chunk(page_number=2, chunk_index=3))
    assert chunk.chunk_id == f"{SHA}:2:3"


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"doc_sha256": "abc"}, ("doc_sha256", "string_pattern_mismatch")),
        ({"doc_sha256": SHA.upper()}, ("doc_sha256", "string_pattern_mismatch")),
        ({"page_number": 0}, ("page_number", "greater_than_equal")),
        ({"chunk_index": -1}, ("chunk_index", "greater_than_equal")),
        ({"text": ""}, ("text", "string_too_short")),
    ],
)
def test_chunk_rejects_invalid_values(overrides, expected):
    with pytest.raises(ValidationError) as exc_info:
        Chunk(**valid_chunk(**overrides))
    assert expected in error_types(exc_info)


def test_chunk_index_zero_is_allowed():
    assert Chunk(**valid_chunk(chunk_index=0)).chunk_index == 0


def test_chunk_rejects_unknown_fields_and_is_frozen():
    with pytest.raises(ValidationError):
        Chunk(**valid_chunk(), page=1)
    chunk = Chunk(**valid_chunk())
    with pytest.raises(ValidationError):
        chunk.text = "muutettu"


# --- split_words -----------------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "   ", "\n\t \n"])
def test_text_without_words_gives_no_chunks(text):
    assert split_words(text, size=10, overlap=3) == []


def test_short_text_is_one_chunk_with_normalised_whitespace():
    assert split_words("Vuokra   on\n1045 €\t/kk", size=10, overlap=3) == ["Vuokra on 1045 € /kk"]


def test_exactly_size_words_is_one_chunk():
    assert split_words(words(10), size=10, overlap=3) == [words(10)]


def test_one_word_too_many_gives_a_second_chunk_that_starts_size_minus_overlap_later():
    assert split_words(words(11), size=10, overlap=3) == [
        "w0 w1 w2 w3 w4 w5 w6 w7 w8 w9",
        "w7 w8 w9 w10",
    ]


def test_windows_step_by_size_minus_overlap():
    assert split_words(words(25), size=10, overlap=3) == [
        "w0 w1 w2 w3 w4 w5 w6 w7 w8 w9",
        "w7 w8 w9 w10 w11 w12 w13 w14 w15 w16",
        "w14 w15 w16 w17 w18 w19 w20 w21 w22 w23",
        "w21 w22 w23 w24",
    ]


def test_zero_overlap_cuts_cleanly():
    assert split_words(words(6), size=3, overlap=0) == ["w0 w1 w2", "w3 w4 w5"]


@pytest.mark.parametrize("n", [1, 9, 10, 11, 17, 100, 1001])
def test_no_word_is_lost_and_neighbours_share_exactly_overlap_words(n):
    size, overlap = 10, 3
    chunks = [c.split() for c in split_words(words(n), size=size, overlap=overlap)]

    assert all(1 <= len(c) <= size for c in chunks)
    rebuilt = chunks[0] + [w for c in chunks[1:] for w in c[overlap:]]
    assert rebuilt == words(n).split()  # every word, in order, exactly once
    for left, right in pairwise(chunks):
        assert left[-overlap:] == right[:overlap]


@pytest.mark.parametrize(
    ("size", "overlap"),
    [(0, 0), (-5, 0), (10, -1), (10, 10), (10, 11)],
)
def test_invalid_size_or_overlap_is_rejected(size, overlap):
    with pytest.raises(ValueError):  # noqa: PT011
        split_words(words(50), size=size, overlap=overlap)


# --- chunk_document (worked example, tested through your code) ------------------------


def make_record(*page_texts: str) -> DocumentRecord:
    return DocumentRecord(
        sha256=SHA,
        original_filename="sopimus.pdf",
        size_bytes=1,
        ingested_at=datetime(2026, 12, 15, tzinfo=UTC),
        pages=[
            PageRecord(page_number=i, text=t, method="text_layer")
            for i, t in enumerate(page_texts, start=1)
        ],
    )


def test_chunks_never_cross_a_page_boundary():
    chunks = chunk_document(make_record(words(12), "toinen sivu"), size=10, overlap=3)

    assert [(c.page_number, c.chunk_index) for c in chunks] == [(1, 0), (1, 1), (2, 0)]
    assert chunks[2].text == "toinen sivu"  # page 2 does not start with page 1's tail


def test_empty_page_gives_no_chunks_but_other_pages_do():
    chunks = chunk_document(make_record("", "sisältöä"), size=10, overlap=3)
    assert [(c.page_number, c.text) for c in chunks] == [(2, "sisältöä")]


def test_chunking_is_deterministic():
    record = make_record(words(40), words(7))
    first = chunk_document(record, size=10, overlap=3)
    assert chunk_document(record, size=10, overlap=3) == first
    assert len({c.chunk_id for c in first}) == len(first)  # ids are unique


def test_every_demo_document_gives_chunks_within_size(demo_dir):
    for pdf in sorted(demo_dir.glob("*.pdf")):
        pages = [p for p in extract_pages(pdf) if not p.needs_ocr]
        if not pages:
            continue  # the scan has no text layer; OCR is tested elsewhere
        record = DocumentRecord(
            sha256=file_sha256(pdf),
            original_filename=pdf.name,
            size_bytes=pdf.stat().st_size,
            ingested_at=datetime(2026, 12, 15, tzinfo=UTC),
            pages=[
                PageRecord(page_number=p.page_number, text=p.text, method="text_layer")
                for p in pages
            ],
        )
        chunks = chunk_document(record)
        assert chunks, pdf.name
        assert all(len(c.text.split()) <= DEFAULT_SIZE for c in chunks), pdf.name
