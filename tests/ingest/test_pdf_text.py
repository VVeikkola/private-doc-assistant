import pytest
from pypdf import PdfWriter

from doc_assistant.ingest.pdf_text import (
    DEFAULT_MIN_CHARS,
    ExtractionError,
    PageText,
    extract_pages,
    needs_ocr,
)

TEXT_PDF = "01_sahkosopimus.pdf"
INVOICE_PDF = "04_lasku_sahko_2026-11.pdf"
SCANNED_PDF = "06_kuitti_astianpesukone_skannattu.pdf"


# --- needs_ocr: a pure function, no files needed -------------------------------------


@pytest.mark.parametrize("text", ["", "   ", "\n\t \n"])
def test_blank_text_needs_ocr(text):
    assert needs_ocr(text)


def test_short_scanner_footer_needs_ocr():
    assert needs_ocr("Sivu 1/3")


def test_real_paragraph_does_not_need_ocr():
    assert not needs_ocr("Sopimuskausi alkaa 1.4.2025 ja päättyy 31.3.2027.")


def test_whitespace_does_not_count():
    assert not needs_ocr("a b c d e", min_chars=5)
    assert needs_ocr("a b c d", min_chars=5)
    assert needs_ocr("a\n\n\n\nb\n\n\n\nc", min_chars=5)


def test_threshold_boundary():
    assert not needs_ocr("x" * DEFAULT_MIN_CHARS)
    assert needs_ocr("x" * (DEFAULT_MIN_CHARS - 1))


@pytest.mark.parametrize("min_chars", [0, -5])
def test_invalid_min_chars_raises(min_chars):
    with pytest.raises(ValueError, match="min_chars"):
        needs_ocr("some text", min_chars=min_chars)


# --- extract_pages: real PDFs from the demo generator ---------------------------------


def test_text_pdf(demo_dir):
    pages = extract_pages(demo_dir / TEXT_PDF)
    assert len(pages) == 1
    page = pages[0]
    assert isinstance(page, PageText)
    assert page.page_number == 1
    assert not page.needs_ocr
    assert "Sähkönmyyntisopimus" in page.text


def test_scanned_pdf_is_flagged(demo_dir):
    [page] = extract_pages(demo_dir / SCANNED_PDF)
    assert page.needs_ocr


def test_detection_matches_manifest(demo_dir, manifest):
    for doc in manifest["documents"]:
        pages = extract_pages(demo_dir / doc["filename"])
        assert [p.needs_ocr for p in pages] == [doc["scanned"]], doc["filename"]


@pytest.fixture
def mixed_pdf(demo_dir, tmp_path):
    """Three pages: text, scanned, text. Like a contract with a scanned signature page."""
    writer = PdfWriter()
    for name in (TEXT_PDF, SCANNED_PDF, INVOICE_PDF):
        writer.append(demo_dir / name)
    path = tmp_path / "mixed.pdf"
    writer.write(path)
    return path


def test_mixed_document_is_classified_per_page(mixed_pdf):
    pages = extract_pages(mixed_pdf)
    assert [p.page_number for p in pages] == [1, 2, 3]
    assert [p.needs_ocr for p in pages] == [False, True, False]


def test_extract_pages_uses_given_limit(demo_dir):
    [page] = extract_pages(demo_dir / INVOICE_PDF, min_chars=100_000)
    assert page.needs_ocr


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_pages(tmp_path / "nope.pdf")


@pytest.mark.parametrize("content", [b"", b"not a pdf at all"], ids=["empty", "garbage"])
def test_unreadable_file_raises_extraction_error(tmp_path, content):
    path = tmp_path / "broken.pdf"
    path.write_bytes(content)
    with pytest.raises(ExtractionError, match="broken.pdf") as exc_info:
        extract_pages(path)
    assert exc_info.value.__cause__ is not None  # original pypdf error kept for debugging
