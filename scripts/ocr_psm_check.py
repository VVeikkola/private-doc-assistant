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

--strips N also reads the page as N horizontal strips cut at blank rows (a horizontal
projection profile), so the layout analysis sees one part of the page at a time; the row
reports how many cuts fell in a blank gap and how many had to be forced through ink.

Usage (on the Mac; terms are generic words you expect in the passage, not content):
    uv run python scripts/ocr_psm_check.py inbox-or-processed/folder/*.jpeg --find kuukautta
    uv run python scripts/ocr_psm_check.py folder/* --find kuukautta --psm 3 --strips 4
"""

import argparse
import io
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

from doc_assistant.ingest.ocr import DEFAULT_LANG, preprocess
from doc_assistant.ingest.photos import load_photo

OCR_DPI = 300  # the value the pipeline uses; photos carry no meaningful dpi
DEFAULT_PSMS = (3, 4, 6, 11)
LOW_CONFIDENCE = 60.0
INK_THRESHOLD = 128  # after autocontrast: darker than this is ink
BLANK_ROW_INK = 0.01  # a row with at most 1 % ink pixels is a gap between text lines
PROFILE_COLUMNS = (0.2, 0.8)  # measure ink only here: photo edges show the table, not paper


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


def blank_row_cuts(image: Image.Image, parts: int) -> tuple[list[int], int]:
    """Where to cut the page into ``parts`` horizontal strips without splitting a line.

    A horizontal projection profile: the share of ink pixels in every row, measured over
    the middle columns only (the dark table around the paper would make every row look
    inked; measured 2026-12-17 on a demo photo: 0 blank rows full width, 2 330 in the
    middle 60 %). Each cut goes
    to the blank row nearest the even split point, searched within half a strip; if no row
    there is blank (a shadow, a photo, a table), the cut is forced at the split point.
    Returns (cut rows from top to bottom, how many were forced).
    """
    gray = ImageOps.autocontrast(ImageOps.grayscale(image), cutoff=1)
    ink = gray.point(lambda p: 255 if p < INK_THRESHOLD else 0)
    width, height = ink.size
    left, right = (int(width * f) for f in PROFILE_COLUMNS)
    middle = ink.crop((left, 0, right, height)).resize((1, height), Image.Resampling.BOX)
    row_ink = [v / 255 for v in middle.get_flattened_data()]
    reach = height // (2 * parts)
    cuts, forced = [], 0
    for i in range(1, parts):
        target = height * i // parts
        window = range(max(0, target - reach), min(height, target + reach + 1))
        blank = [row for row in window if row_ink[row] <= BLANK_ROW_INK]
        if blank:
            cuts.append(min(blank, key=lambda row: abs(row - target)))
        else:
            cuts.append(target)
            forced += 1
    return cuts, forced


def strips_tsv(image: Image.Image, psm: int, parts: int) -> tuple[str, int, int]:
    """OCR each strip separately; one TSV with the word rows of all strips, in order."""
    cuts, forced = blank_row_cuts(image, parts)
    edges = [0, *cuts, image.height]
    header, rows = "", []
    for top, bottom in zip(edges, edges[1:], strict=False):
        if bottom - top < 10:  # nothing to read in a sliver
            continue
        lines = run_tsv(image.crop((0, top, image.width, bottom)), psm).splitlines()
        header, rows = lines[0] if lines else header, rows + lines[1:]
    return "\n".join([header, *rows]), len(cuts) - forced, forced


def format_row(label: str, stats: OcrStats, seconds: float, extra: str = "") -> str:
    terms = "  ".join(f"{t}={n}" for t, n in stats.term_counts.items())
    return (
        f"  {label}: {stats.words:4} words, conf {stats.mean_confidence:4.1f}, "
        f"low {stats.low_confidence_share:4.0%}, {seconds:5.1f} s  {terms}  {extra}"
    ).rstrip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--find", nargs="*", default=[], help="generic words to count")
    parser.add_argument("--psm", nargs="*", type=int, default=list(DEFAULT_PSMS))
    parser.add_argument(
        "--strips", type=int, default=0, help="also OCR the page as N strips cut at blank rows"
    )
    args = parser.parse_args()
    for index, path in enumerate(args.images, start=1):
        image = preprocess(load_photo(path))
        print(f"photo {index}:")
        for psm in args.psm:
            start = time.perf_counter()
            stats = summarize_tsv(run_tsv(image, psm), args.find)
            print(format_row(f"psm {psm:>2}", stats, time.perf_counter() - start))
            if args.strips > 1:
                start = time.perf_counter()
                tsv, blank, forced = strips_tsv(image, psm, args.strips)
                stats = summarize_tsv(tsv, args.find)
                cuts = f"cuts {blank} blank / {forced} forced"
                label = f"strips {args.strips} psm {psm:>2}"
                print(format_row(label, stats, time.perf_counter() - start, cuts))


if __name__ == "__main__":
    main()
