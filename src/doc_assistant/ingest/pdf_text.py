"""Per-page text extraction from PDFs, and detection of pages that need OCR."""

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

# A page whose text layer has fewer meaningful characters than this is treated as a scan.
# See planning/decisions.md D-017 for why 20.
DEFAULT_MIN_CHARS = 20


class ExtractionError(Exception):
    """The file exists but could not be read as a PDF (corrupt, empty, encrypted, ...)."""


@dataclass(frozen=True)
class PageText:
    """Text found in one PDF page's text layer."""

    page_number: int  # 1-based, the way people and citations count pages
    text: str  # as returned by pypdf; may be "" for scanned pages
    needs_ocr: bool


def needs_ocr(text: str, min_chars: int = DEFAULT_MIN_CHARS) -> bool:
    """Return True if ``text`` has fewer than ``min_chars`` non-whitespace characters.

    Whitespace (spaces, tabs, newlines) does not count: a page with only line breaks
    in its text layer is still a scan.

    Raises:
        ValueError: if ``min_chars`` is less than 1.
    """

    if min_chars < 1:
        raise ValueError(f"min_chars must be at least 1, got {min_chars}")

    visible_chars = len("".join(text.split()))

    return visible_chars < min_chars


def extract_pages(path: Path, min_chars: int = DEFAULT_MIN_CHARS) -> list[PageText]:
    """Extract the text layer of every page of the PDF at ``path`` with pypdf.

    Every page is returned, in order. Pages whose text layer is (almost) empty get
    ``needs_ocr=True``; running OCR on them is a separate step.

    Raises:
        FileNotFoundError: if ``path`` does not exist.
        ExtractionError: if pypdf cannot read the file. The message names the file,
            and the original pypdf exception is kept as ``__cause__``.
    """
    try:
        reader = PdfReader(path)
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            pages.append(
                PageText(page_number=number, text=text, needs_ocr=needs_ocr(text, min_chars))
            )
    except PyPdfError as e:
        raise ExtractionError(f"Error reading PDF file: {path}") from e
    return pages
