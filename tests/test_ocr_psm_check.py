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
