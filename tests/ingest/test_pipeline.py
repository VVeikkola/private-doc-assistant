"""Tests for the ingestion pipeline.

OCR is replaced by a fake (`FakeOcr`) so these tests are fast and do not need Tesseract.
One test at the end uses real OCR on the demo scan.
"""

import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pypdf import PdfWriter

from doc_assistant.ingest.hashing import file_sha256
from doc_assistant.ingest.ocr import OcrError, tesseract_languages
from doc_assistant.ingest.pipeline import build_record, ingest_file, ingest_inbox
from doc_assistant.storage import InMemoryDocumentStore

NOW = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
TEXT_PDF = "01_sahkosopimus.pdf"
SCAN_PDF = "06_kuitti_astianpesukone_skannattu.pdf"


class FakeOcr:
    """Stands in for ocr_page: returns fixed text and remembers every call."""

    def __init__(self, fail: bool = False) -> None:
        self.calls: list[tuple[Path, int]] = []
        self.fail = fail

    def __call__(self, pdf_path: Path, page_number: int) -> str:
        self.calls.append((pdf_path, page_number))
        if self.fail:
            raise OcrError("tesseract crashed (fake)")
        return f"OCR TEXT page {page_number}"


@pytest.fixture
def dirs(tmp_path):
    inbox, processed, failed = tmp_path / "inbox", tmp_path / "processed", tmp_path / "failed"
    inbox.mkdir()
    return inbox, processed, failed


@pytest.fixture
def store():
    return InMemoryDocumentStore()


def drop(demo_dir: Path, inbox: Path, name: str, as_name: str | None = None) -> Path:
    """Copy a demo document into the inbox (optionally under another name)."""
    return Path(shutil.copy(demo_dir / name, inbox / (as_name or name)))


def files_in(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


# --- build_record ----------------------------------------------------------------------


def test_build_record_text_pdf(demo_dir):
    path = demo_dir / TEXT_PDF
    ocr = FakeOcr()
    record = build_record(path, file_sha256(path), NOW, ocr=ocr)

    assert record.sha256 == file_sha256(path)
    assert record.original_filename == TEXT_PDF
    assert record.size_bytes == path.stat().st_size
    assert record.ingested_at == NOW
    assert {p.method for p in record.pages} == {"text_layer"}
    assert "Revontuli Energia Oy" in record.pages[0].text
    assert ocr.calls == []  # text pages never pay for OCR


def test_build_record_scanned_pdf_uses_ocr(demo_dir):
    path = demo_dir / SCAN_PDF
    ocr = FakeOcr()
    record = build_record(path, file_sha256(path), NOW, ocr=ocr)

    assert [p.method for p in record.pages] == ["ocr"]
    assert record.pages[0].text == "OCR TEXT page 1"
    assert ocr.calls == [(path, 1)]


# --- ingest_file: the three outcomes ---------------------------------------------------


def test_new_file_is_ingested_and_moved(demo_dir, dirs, store):
    inbox, processed, failed = dirs
    path = drop(demo_dir, inbox, TEXT_PDF)
    sha = file_sha256(path)

    result = ingest_file(path, store, processed, failed, now=NOW, ocr=FakeOcr())

    assert result.status == "ingested"
    assert result.filename == TEXT_PDF
    assert result.sha256 == sha
    assert result.reason is None
    assert store.contains(sha)
    assert files_in(inbox) == []
    assert files_in(processed) == [f"{sha}.pdf"]
    assert file_sha256(processed / f"{sha}.pdf") == sha  # same bytes, nothing rewritten


def test_same_content_again_is_a_duplicate(demo_dir, dirs, store):
    inbox, processed, failed = dirs
    first = drop(demo_dir, inbox, TEXT_PDF, as_name="lasku.pdf")
    ingest_file(first, store, processed, failed, now=NOW, ocr=FakeOcr())

    second = drop(demo_dir, inbox, TEXT_PDF, as_name="lasku (1).pdf")
    result = ingest_file(second, store, processed, failed, now=NOW, ocr=FakeOcr())

    assert result.status == "duplicate"
    assert files_in(inbox) == []  # the inbox empties
    assert len(files_in(processed)) == 1  # still one copy
    assert store.get(result.sha256).original_filename == "lasku.pdf"  # first wins


def test_duplicate_scan_does_not_run_ocr_again(demo_dir, dirs, store):
    inbox, processed, failed = dirs
    ingest_file(drop(demo_dir, inbox, SCAN_PDF), store, processed, failed, ocr=FakeOcr())

    ocr = FakeOcr()
    result = ingest_file(drop(demo_dir, inbox, SCAN_PDF), store, processed, failed, ocr=ocr)

    assert result.status == "duplicate"
    assert ocr.calls == []


def test_corrupt_file_goes_to_failed_with_reason(dirs, store):
    inbox, processed, failed = dirs
    path = inbox / "rikki.pdf"
    path.write_bytes(b"this is not a pdf")
    sha = file_sha256(path)

    result = ingest_file(path, store, processed, failed, now=NOW, ocr=FakeOcr())

    assert result.status == "failed"
    assert result.reason  # not None, not empty
    assert not store.contains(sha)
    assert files_in(inbox) == []
    assert files_in(processed) == []
    assert files_in(failed) == [f"{sha}.pdf", f"{sha}.pdf.error.txt"]
    assert "rikki.pdf" in (failed / f"{sha}.pdf.error.txt").read_text(encoding="utf-8")


def test_pdf_with_zero_pages_fails_validation(dirs, store):
    """extract_pages returns [], and DocumentRecord requires at least one page."""
    inbox, processed, failed = dirs
    path = inbox / "tyhja.pdf"
    with path.open("wb") as f:
        PdfWriter().write(f)

    result = ingest_file(path, store, processed, failed, now=NOW, ocr=FakeOcr())

    assert result.status == "failed"
    assert "ValidationError" in result.reason
    assert not store.contains(result.sha256)


def test_ocr_error_fails_the_file_and_stores_nothing(demo_dir, dirs, store):
    inbox, processed, failed = dirs
    path = drop(demo_dir, inbox, SCAN_PDF)

    result = ingest_file(path, store, processed, failed, now=NOW, ocr=FakeOcr(fail=True))

    assert result.status == "failed"
    assert "OcrError" in result.reason
    assert not store.contains(result.sha256)
    assert files_in(processed) == []


def test_non_pdf_file_is_failed_as_unsupported(dirs, store):
    inbox, processed, failed = dirs
    path = inbox / "muistiinpano.txt"
    path.write_text("ei pdf", encoding="utf-8")

    result = ingest_file(path, store, processed, failed, now=NOW, ocr=FakeOcr())

    assert result.status == "failed"
    assert "unsupported" in result.reason
    assert files_in(inbox) == []


def test_recovers_when_crash_happened_between_store_and_move(demo_dir, dirs, store):
    """Previous run: store.add() succeeded, then the program died before the move.

    The record exists but processed/ has no copy. The next run must keep the file
    (move it to processed/), not delete it.
    """
    inbox, processed, failed = dirs
    path = drop(demo_dir, inbox, TEXT_PDF)
    sha = file_sha256(path)
    store.add(build_record(path, sha, NOW, ocr=FakeOcr()))  # the "crashed" run

    result = ingest_file(path, store, processed, failed, now=NOW, ocr=FakeOcr())

    assert result.status == "duplicate"
    assert files_in(inbox) == []
    assert files_in(processed) == [f"{sha}.pdf"]


# --- ingest_inbox --------------------------------------------------------------------


def test_whole_demo_inbox_twice_is_idempotent(demo_dir, dirs, store):
    inbox, processed, failed = dirs
    names = sorted(p.name for p in demo_dir.glob("*.pdf"))
    for name in names:
        drop(demo_dir, inbox, name)

    first = ingest_inbox(inbox, store, processed, failed, ocr=FakeOcr())
    assert [r.status for r in first] == ["ingested"] * len(names)
    assert ingest_inbox(inbox, store, processed, failed, ocr=FakeOcr()) == []  # inbox empty

    for name in names:  # the same files dropped again
        drop(demo_dir, inbox, name)
    second = ingest_inbox(inbox, store, processed, failed, ocr=FakeOcr())
    assert [r.status for r in second] == ["duplicate"] * len(names)
    assert len(files_in(processed)) == len(names)


# --- real OCR, end to end --------------------------------------------------------------


def has_finnish_ocr() -> bool:
    try:
        return "fin" in tesseract_languages()
    except OcrError:  # tesseract not installed
        return False


@pytest.mark.skipif(not has_finnish_ocr(), reason="tesseract-ocr-fin missing")
def test_scan_end_to_end_with_real_ocr(demo_dir, dirs, store, manifest):
    inbox, processed, failed = dirs
    result = ingest_file(drop(demo_dir, inbox, SCAN_PDF), store, processed, failed)

    assert result.status == "ingested"
    scan = next(d for d in manifest["documents"] if d["filename"] == SCAN_PDF)
    iban = scan["planted_pii"]["iban"]
    assert iban.replace(" ", "") in store.get(result.sha256).pages[0].text.replace(" ", "")
