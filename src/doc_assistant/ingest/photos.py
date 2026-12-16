"""Phone photos as documents: a folder of photos = one document, one photo = one page (D-029).

Phone JPEGs need two fixes before OCR, both seen on real files:
  - MPO: one file holds several images (the photo + an HDR gain map). Only frame 1 is a page.
  - EXIF orientation: pixels are stored sideways; a tag says how to turn them upright.
"""

import hashlib
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

from doc_assistant.ingest.hashing import file_sha256
from doc_assistant.ingest.ocr import ocr_image, preprocess
from doc_assistant.models import DocumentRecord, PageRecord

PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png"}

PhotoOcrFn = Callable[[Image.Image], str]  # upright image -> text


def is_photo(path: Path) -> bool:
    """A visible file with a photo suffix (case-insensitive: phones write .JPG too)."""
    return (
        path.is_file() and not path.name.startswith(".") and path.suffix.lower() in PHOTO_SUFFIXES
    )


def photo_pages(folder: Path) -> list[Path]:
    """The photos in ``folder`` in page order: sorted by file name.

    Phones number shots in capture order (IMG_3977, IMG_3978, ...), so name order is the
    order the pages were photographed. Other files (notes, .DS_Store) are ignored.
    """
    return sorted((p for p in folder.iterdir() if is_photo(p)), key=lambda p: p.name)


def load_photo(path: Path) -> Image.Image:
    """Open a photo as an upright RGB image: frame 1 only, EXIF orientation applied.

    The returned image is fully loaded, so it stays usable after the file is closed.
    """
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img.convert("RGB"))


def photo_set_sha256(paths: Sequence[Path]) -> str:
    """Identity of a document made of several files, in page order (D-029).

    The SHA-256 of each file's SHA-256 (64 hex chars), joined with "\\n", encoded as
    UTF-8. Depends only on the files' contents and their order, never on file names.
    Raises ValueError for an empty sequence: a document has at least one page.
    """
    if not paths:
        raise ValueError("a document needs at least one photo")
    joined = "\n".join(file_sha256(p) for p in paths)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def ocr_photo(image: Image.Image) -> str:
    """The pipeline's default photo OCR: same cleaning and Tesseract settings as scans."""
    return ocr_image(preprocess(image))


def build_photo_record(
    paths: Sequence[Path],
    name: str,
    sha256: str,
    now: datetime,
    ocr: PhotoOcrFn = ocr_photo,
) -> DocumentRecord:
    """Turn photos (already in page order) into one DocumentRecord, every page by OCR.

    ``name`` becomes original_filename: the folder name, or the file name of a single photo.
    """
    pages = [
        PageRecord(page_number=number, text=ocr(load_photo(path)), method="ocr")
        for number, path in enumerate(paths, start=1)
    ]
    return DocumentRecord(
        sha256=sha256,
        original_filename=name,
        size_bytes=sum(path.stat().st_size for path in paths),
        ingested_at=now,
        pages=pages,
    )
