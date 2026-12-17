"""The PSM check script runs on real documents on the Mac, so its output must be numbers."""

import subprocess
import sys
from pathlib import Path

import pytest

from doc_assistant.ingest.ocr import OcrError, tesseract_languages


def has_finnish_ocr() -> bool:
    try:
        return "fin" in tesseract_languages()
    except OcrError:
        return False


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ocr_psm_check.py"


@pytest.mark.skipif(not has_finnish_ocr(), reason="tesseract-ocr-fin missing")
def test_prints_counts_but_no_recognised_text(demo_dir, manifest):
    lease = next(s for s in manifest["photos"] if s["folder"] == "photos/vuokrasopimus")
    page_2 = demo_dir / lease["folder"] / lease["pages"][1]["file"]
    out = subprocess.run(
        [sys.executable, str(SCRIPT), str(page_2), "--find", "kuukautta", "--psm", "3", "6"],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip

    rows = [line for line in out.splitlines() if line.strip().startswith("psm")]
    assert len(rows) == 2
    assert "kuukautta=2" in rows[0]  # the two bullets: "kolme (3) kuukautta", "kuusi (6) …"
    assert page_2.name not in out
    for word in ["Irtisanomisaika", "vuokrasuhde", "kalenterikuukausi", "Avaimet"]:
        assert word not in out


def load_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("ocr_psm_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_blank_row_cuts_land_in_the_white_gaps_between_lines():
    from PIL import Image, ImageDraw

    img = Image.new("L", (200, 300), 255)
    draw = ImageDraw.Draw(img)
    for top in (20, 90, 160, 230):  # four "text lines", 20 px tall
        draw.rectangle((10, top, 190, top + 20), fill=0)
    cuts, forced = load_script().blank_row_cuts(img, parts=3)
    assert len(cuts) == 2
    assert forced == 0
    for cut in cuts:
        assert not any(top <= cut <= top + 20 for top in (20, 90, 160, 230))


def test_blank_row_cuts_force_a_cut_when_no_row_is_blank():
    from PIL import Image

    cuts, forced = load_script().blank_row_cuts(Image.new("L", (50, 90), 0), parts=3)
    assert cuts == [30, 60]
    assert forced == 2


@pytest.mark.skipif(not has_finnish_ocr(), reason="tesseract-ocr-fin missing")
def test_strips_row_reads_the_same_terms_and_reports_the_cuts(demo_dir, manifest):
    lease = next(s for s in manifest["photos"] if s["folder"] == "photos/vuokrasopimus")
    page_2 = demo_dir / lease["folder"] / lease["pages"][1]["file"]
    out = subprocess.run(
        [sys.executable, str(SCRIPT), str(page_2), "--find", "kuukautta",
         "--psm", "3", "--strips", "3"],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    strips = [line for line in out.splitlines() if "strips" in line]
    assert len(strips) == 1
    assert "kuukautta=2" in strips[0]
    assert "cuts 2 blank / 0 forced" in strips[0]
