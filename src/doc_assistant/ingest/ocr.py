"""OCR for PDF pages without a text layer: render with PDFium, read with Tesseract.

Tesseract is called as a subprocess (the `tesseract` CLI), so there is no Python wrapper
dependency and the exact command is easy to reproduce by hand when tuning.

Defaults follow the Tesseract docs ("Improving the quality of the output"): images of at
least 300 dpi, and page segmentation mode 3 (fully automatic, one page of text).
A 3x3 median filter removes speckle noise before OCR (see planning/decisions.md D-018).
"""

import io
import shutil
import subprocess
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageFilter, ImageOps

DEFAULT_LANG = "fin"
DEFAULT_DPI = 300
DEFAULT_PSM = 3  # fully automatic page segmentation, no orientation detection
DEFAULT_TIMEOUT_S = 180  # generous: a 2-core 2012 CPU can take tens of seconds per page
PDFIUM_BASE_DPI = 72


class OcrError(Exception):
    """OCR could not run or failed (Tesseract missing, language missing, crash, timeout)."""


def tesseract_languages() -> set[str]:
    """Return the language packs installed for Tesseract, e.g. {"eng", "fin", "osd"}."""
    result = _run_tesseract(["--list-langs"], timeout=30)
    lines = result.stdout.decode().splitlines()
    # First line is a header: 'List of available languages in "/usr/share/..." (3):'
    return {line.strip() for line in lines[1:] if line.strip()}


def render_page(pdf_path: Path, page_number: int, dpi: int = DEFAULT_DPI) -> Image.Image:
    """Render one page (1-based) of the PDF to a grayscale image at ``dpi``."""
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        if not 1 <= page_number <= len(pdf):
            raise ValueError(f"page_number {page_number} out of range 1..{len(pdf)}")
        bitmap = pdf[page_number - 1].render(scale=dpi / PDFIUM_BASE_DPI)
        return ImageOps.grayscale(bitmap.to_pil())
    finally:
        pdf.close()


def preprocess(image: Image.Image) -> Image.Image:
    """Clean a rendered page before OCR: grayscale and remove speckle noise."""
    return ImageOps.grayscale(image).filter(ImageFilter.MedianFilter(3))


def ocr_image(
    image: Image.Image,
    lang: str = DEFAULT_LANG,
    dpi: int = DEFAULT_DPI,
    psm: int = DEFAULT_PSM,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> str:
    """Run Tesseract on an image and return the recognised text."""
    png = io.BytesIO()
    image.save(png, format="PNG", dpi=(dpi, dpi))
    args = ["stdin", "stdout", "-l", lang, "--psm", str(psm), "--dpi", str(dpi)]
    result = _run_tesseract(args, stdin=png.getvalue(), timeout=timeout)
    return result.stdout.decode("utf-8", errors="replace")


def ocr_page(
    pdf_path: Path,
    page_number: int,
    lang: str = DEFAULT_LANG,
    dpi: int = DEFAULT_DPI,
    psm: int = DEFAULT_PSM,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> str:
    """OCR one page (1-based) of a PDF.

    Raises:
        ValueError: if ``page_number`` is outside the document.
        OcrError: if Tesseract is missing, lacks ``lang``, fails or times out.
    """
    image = preprocess(render_page(pdf_path, page_number, dpi=dpi))
    return ocr_image(image, lang=lang, dpi=dpi, psm=psm, timeout=timeout)


def _run_tesseract(
    args: list[str], stdin: bytes | None = None, timeout: float = DEFAULT_TIMEOUT_S
) -> subprocess.CompletedProcess[bytes]:
    exe = shutil.which("tesseract")
    if exe is None:
        raise OcrError("tesseract not found; install it with: sudo apt install tesseract-ocr")
    try:
        result = subprocess.run(
            [exe, *args], input=stdin, capture_output=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired as e:
        raise OcrError(f"tesseract timed out after {timeout} s") from e
    if result.returncode != 0:
        stderr = result.stderr.decode(errors="replace").strip()
        raise OcrError(f"tesseract failed (exit {result.returncode}): {stderr}")
    return result
