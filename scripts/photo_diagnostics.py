"""Why does OCR find no words in a photo? Prints NUMBERS ONLY, never recognised text.

Safe to run on real documents on the production machine and paste the output: it shows
file index, format, frame count, size, EXIF orientation, brightness/contrast, and for each
of the four 90-degree rotations how many words OCR finds and how confident it is (mean
Tesseract confidence 0-100: real text scores high, text read sideways scores low).
File names are replaced by their position so nothing identifying leaves the machine.

Usage (on the Mac):
    uv run python scripts/photo_diagnostics.py failed/*.jpeg
"""

import argparse
import io
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageOps, ImageSequence, ImageStat

from doc_assistant.ingest.ocr import DEFAULT_LANG, DEFAULT_PSM, preprocess

EXIF_ORIENTATION = 0x0112
OCR_DPI = 300  # the value the pipeline uses; photos carry no meaningful dpi
ROTATIONS = (0, 90, 180, 270)


def describe(image: Image.Image) -> str:
    gray = ImageOps.grayscale(image)
    stat = ImageStat.Stat(gray)
    return (
        f"{image.width}x{image.height} {image.mode:<4} "
        f"brightness {stat.mean[0]:5.1f} contrast {stat.stddev[0]:5.1f}"
    )


def ocr_stats(image: Image.Image) -> tuple[int, float]:
    """(words, mean confidence) from Tesseract's TSV output; the text itself is dropped."""
    png = io.BytesIO()
    image.save(png, format="PNG", dpi=(OCR_DPI, OCR_DPI))
    args = ["stdin", "stdout", "-l", DEFAULT_LANG, "--psm", str(DEFAULT_PSM),
            "--dpi", str(OCR_DPI), "tsv"]  # fmt: skip
    exe = shutil.which("tesseract") or "tesseract"
    out = subprocess.run([exe, *args], input=png.getvalue(), capture_output=True, check=True)
    confidences = []
    for row in out.stdout.decode("utf-8", errors="replace").splitlines()[1:]:
        cols = row.split("\t")
        if len(cols) == 12 and cols[11].strip() and float(cols[10]) >= 0:
            confidences.append(float(cols[10]))
    mean = sum(confidences) / len(confidences) if confidences else 0.0
    return len(confidences), mean


def stats_per_rotation(image: Image.Image) -> str:
    cleaned = preprocess(image)
    parts = []
    for angle in ROTATIONS:
        words, conf = ocr_stats(cleaned.rotate(-angle, expand=True))  # negative = clockwise
        parts.append(f"{angle:>3}°: {words:4} words, conf {conf:4.1f}")
    return "\n".join(f"    {p}" for p in parts)


def diagnose(index: int, path: Path) -> None:
    with Image.open(path) as img:
        frames = getattr(img, "n_frames", 1)
        orientation = img.getexif().get(EXIF_ORIENTATION, "-")
        dpi = img.info.get("dpi", "-")
        print(f"file {index}: {img.format}, {frames} frame(s), EXIF orientation {orientation}")
        print(f"  dpi metadata {dpi}")
        for number, frame in enumerate(ImageSequence.Iterator(img), start=1):
            frame = frame.convert("RGB")
            print(f"  frame {number}: {describe(frame)}")
        img.seek(0)  # the iterator left us on the last frame; the photo is frame 1
        main = ImageOps.exif_transpose(img).convert("RGB")
        print(f"  main frame, EXIF applied: {describe(main)}")
        print("  OCR after EXIF, by extra clockwise rotation:")
        print(stats_per_rotation(main))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    for index, path in enumerate(args.images, start=1):
        diagnose(index, path)


if __name__ == "__main__":
    main()
