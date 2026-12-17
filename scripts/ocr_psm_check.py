"""Which Tesseract page segmentation mode (PSM) reads a photo best? Prints NUMBERS ONLY.

Safe to run on real documents on the production machine and paste the output. For each
photo (named by position, never by file name) and each PSM it prints how many words OCR
found, their mean confidence, the share of low-confidence words, how many times each
--find term occurs, and the OCR time. The recognised text itself is never printed.

The photo is prepared exactly as ingestion prepares it (EXIF rotation applied, then
ocr.preprocess); only the PSM changes, so one variable changes at a time.

PSM values tried by default (Tesseract manual, "Page segmentation method"):
  3  fully automatic page segmentation (the pipeline default, D-019)
  4  assume a single column of text of variable sizes
  6  assume a single uniform block of text
  11 sparse text: find as much text as possible in no particular order

Usage (on the Mac; terms are generic words you expect in the passage, not content):
    uv run python scripts/ocr_psm_check.py inbox-or-processed/folder/*.jpeg --find kuukautta
"""

import argparse
import io
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from doc_assistant.ingest.ocr import DEFAULT_LANG, preprocess
from doc_assistant.ingest.photos import load_photo

OCR_DPI = 300  # the value the pipeline uses; photos carry no meaningful dpi
DEFAULT_PSMS = (3, 4, 6, 11)
LOW_CONFIDENCE = 60.0


@dataclass(frozen=True)
class OcrStats:
    words: int
    mean_confidence: float
    low_confidence_share: float
    term_counts: dict[str, int]


def summarize_tsv(tsv: str, terms: list[str]) -> OcrStats:
    """Numbers from Tesseract TSV output: rows with a word and confidence >= 0 are words.

    A term counts once per word that contains it, case-insensitively, so "kuukautta"
    also counts "kuukautta," and "Kuukautta".
    """
    words, confidences = [], []
    for row in tsv.splitlines()[1:]:  # first row is the header
        cols = row.split("\t")
        if len(cols) == 12 and cols[11].strip() and float(cols[10]) >= 0:
            words.append(cols[11].strip().casefold())
            confidences.append(float(cols[10]))
    n = len(confidences)
    return OcrStats(
        words=n,
        mean_confidence=sum(confidences) / n if n else 0.0,
        low_confidence_share=sum(c < LOW_CONFIDENCE for c in confidences) / n if n else 0.0,
        term_counts={t: sum(t.casefold() in w for w in words) for t in terms},
    )


def run_tsv(image: Image.Image, psm: int) -> str:
    png = io.BytesIO()
    image.save(png, format="PNG", dpi=(OCR_DPI, OCR_DPI))
    args = ["stdin", "stdout", "-l", DEFAULT_LANG, "--psm", str(psm),
            "--dpi", str(OCR_DPI), "tsv"]  # fmt: skip
    exe = shutil.which("tesseract") or "tesseract"
    out = subprocess.run([exe, *args], input=png.getvalue(), capture_output=True, check=True)
    return out.stdout.decode("utf-8", errors="replace")


def format_row(psm: int, stats: OcrStats, seconds: float) -> str:
    terms = "  ".join(f"{t}={n}" for t, n in stats.term_counts.items())
    return (
        f"  psm {psm:>2}: {stats.words:4} words, conf {stats.mean_confidence:4.1f}, "
        f"low {stats.low_confidence_share:4.0%}, {seconds:5.1f} s  {terms}"
    ).rstrip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--find", nargs="*", default=[], help="generic words to count")
    parser.add_argument("--psm", nargs="*", type=int, default=list(DEFAULT_PSMS))
    args = parser.parse_args()
    for index, path in enumerate(args.images, start=1):
        image = preprocess(load_photo(path))
        print(f"photo {index}:")
        for psm in args.psm:
            start = time.perf_counter()
            stats = summarize_tsv(run_tsv(image, psm), args.find)
            print(format_row(psm, stats, time.perf_counter() - start))


if __name__ == "__main__":
    main()
