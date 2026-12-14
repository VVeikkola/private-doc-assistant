import shutil

import pytest
from PIL import Image

from doc_assistant.ingest.ocr import (
    OcrError,
    ocr_page,
    preprocess,
    render_page,
    tesseract_languages,
)

pytestmark = pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract missing")

SCANNED_PDF = "06_kuitti_astianpesukone_skannattu.pdf"


def _require_lang(lang: str) -> None:
    if lang not in tesseract_languages():
        pytest.skip(f"tesseract language pack '{lang}' not installed")


@pytest.fixture(scope="module")
def scanned_doc(manifest):
    return next(d for d in manifest["documents"] if d["scanned"])


def test_render_page_is_grayscale_at_requested_dpi(demo_dir):
    image = render_page(demo_dir / SCANNED_PDF, 1, dpi=150)
    assert image.mode == "L"
    # A4 is 8.27 x 11.69 inches.
    assert image.size == pytest.approx((8.27 * 150, 11.69 * 150), abs=3)


def test_preprocess_removes_isolated_speckles():
    image = Image.new("L", (9, 9), color=255)
    image.putpixel((4, 4), 0)  # one black dot on white
    assert preprocess(image).getpixel((4, 4)) == 255


@pytest.mark.parametrize("page_number", [0, 2])
def test_page_out_of_range_raises(demo_dir, page_number):
    with pytest.raises(ValueError, match="page_number"):
        render_page(demo_dir / SCANNED_PDF, page_number)


def test_missing_language_raises_ocr_error(demo_dir):
    with pytest.raises(OcrError, match="xyz"):
        ocr_page(demo_dir / SCANNED_PDF, 1, lang="xyz")


def test_ocr_reads_planted_values(demo_dir, scanned_doc):
    """Digits are language-independent, so this runs even without the Finnish pack."""
    lang = "fin" if "fin" in tesseract_languages() else "eng"
    text = ocr_page(demo_dir / SCANNED_PDF, 1, lang=lang)
    pii = scanned_doc["planted_pii"]
    for value in (pii["iban"], pii["phone"], "738,00", "12.6.2027", "7781-22A"):
        assert value in text


def test_ocr_finnish_keeps_diacritics(demo_dir, scanned_doc):
    _require_lang("fin")
    text = ocr_page(demo_dir / SCANNED_PDF, 1, lang="fin")
    for word in (scanned_doc["planted_pii"]["name"], "Säilytä", "ostopäivästä", "Yhteensä"):
        assert word in text
