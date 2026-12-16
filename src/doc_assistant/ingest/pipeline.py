"""Ingestion pipeline: inbox entry → DocumentRecord in the store → entry out of the inbox.

An inbox entry is a PDF, a single photo, or a folder of photos (one document, D-029).
Every entry ends in exactly one of three states (planning/decisions.md D-022):
  ingested   record stored, entry moved to processed/<sha256>[.suffix]
  duplicate  content already stored, inbox copy removed (or moved, if processed/ lacks it)
  failed     nothing stored, entry moved to failed/<sha256>[.suffix] + a .error.txt reason
Empty folders are left alone: there is nothing to ingest yet (they may still be filling).

Order matters for crash safety: the record is stored BEFORE the entry is moved.
"""

import shutil
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from doc_assistant.ingest.hashing import file_sha256
from doc_assistant.ingest.ocr import OcrError, ocr_page
from doc_assistant.ingest.pdf_text import ExtractionError, extract_pages
from doc_assistant.ingest.photos import (
    PhotoOcrFn,
    build_photo_record,
    is_photo,
    ocr_photo,
    photo_pages,
    photo_set_sha256,
)
from doc_assistant.models import DocumentRecord, PageRecord
from doc_assistant.storage import DocumentStore

OcrFn = Callable[[Path, int], str]  # (pdf_path, page_number) -> text; ocr_page fits this
Status = Literal["ingested", "duplicate", "failed"]


@dataclass(frozen=True)
class IngestResult:
    """What happened to one inbox file."""

    filename: str  # the name the file had in the inbox
    sha256: str
    status: Status
    reason: str | None = None  # set only when status == "failed"


def target_path(path: Path, folder: Path, sha256: str) -> Path:
    """Where ``path`` goes inside ``folder``: <sha256><suffix> for a file, <sha256> for a
    folder (a folder name like "sopimus.2024" has no real suffix).

    Naming by hash means two different files called "lasku.pdf" never collide.
    """
    suffix = path.suffix.lower() if path.is_file() else ""
    return folder / f"{sha256}{suffix}"


def move_into(path: Path, folder: Path, sha256: str) -> Path:
    """Move a file or folder to ``target_path``, creating ``folder``. Returns the new path."""
    folder.mkdir(parents=True, exist_ok=True)
    target = target_path(path, folder, sha256)
    path.replace(target)  # a rename: atomic within one filesystem, for files and folders
    return target


def remove(path: Path) -> None:
    """Delete an inbox entry: a file, or a folder with everything in it."""
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def record_failure(path: Path, failed_dir: Path, sha256: str, reason: str) -> IngestResult:
    """Move a file that could not be ingested to failed/, with a human-readable reason."""
    target = move_into(path, failed_dir, sha256)
    error_file = target.with_name(target.name + ".error.txt")
    error_file.write_text(f"original filename: {path.name}\nreason: {reason}\n", encoding="utf-8")
    return IngestResult(path.name, sha256, "failed", reason)


def visible(folder: Path) -> list[Path]:
    """Entries of ``folder`` that are not hidden (.DS_Store, .~lock files), sorted by name."""
    return sorted((p for p in folder.iterdir() if not p.name.startswith(".")), key=lambda p: p.name)


def ingest_inbox(
    inbox: Path,
    store: DocumentStore,
    processed_dir: Path,
    failed_dir: Path,
    *,
    ocr: OcrFn = ocr_page,
    photo_ocr: PhotoOcrFn = ocr_photo,
) -> list[IngestResult]:
    """Ingest every visible inbox entry, sorted by name so runs are repeatable.

    Routing: folder → photo document; photo file → one-page photo document; anything
    else → ingest_file (PDFs, and a clear "unsupported file type" failure for the rest).
    """
    results = []
    for entry in visible(inbox):
        if entry.is_dir():
            files = [p for p in visible(entry) if p.is_file()]
            if not files:
                continue  # empty folder: nothing to ingest yet, leave it alone
            if not photo_pages(entry):
                # Identity from whatever is in it, so two such folders never collide.
                sha256 = photo_set_sha256(files)
                reason = "no photos in folder (.jpg/.jpeg/.png); put PDFs directly in the inbox"
                results.append(record_failure(entry, failed_dir, sha256, reason))
                continue
            results.append(
                ingest_photo_set(entry, store, processed_dir, failed_dir, photo_ocr=photo_ocr)
            )
        elif is_photo(entry):
            results.append(
                ingest_photo_set(entry, store, processed_dir, failed_dir, photo_ocr=photo_ocr)
            )
        else:
            results.append(ingest_file(entry, store, processed_dir, failed_dir, ocr=ocr))
    return results


def build_record(path: Path, sha256: str, now: datetime, ocr: OcrFn = ocr_page) -> DocumentRecord:
    """Turn a PDF into a DocumentRecord.

    Pages whose text layer is too thin (PageText.needs_ocr) get their text from ``ocr``
    and method "ocr"; the rest keep the text layer and method "text_layer".

    Raises ExtractionError (unreadable PDF), OcrError (OCR failed) or ValidationError
    (the record breaks a model rule, e.g. a PDF with zero pages).
    """
    pages = []
    for page in extract_pages(path):
        if page.needs_ocr:
            text = ocr(path, page.page_number)
            method = "ocr"
        else:
            text = page.text
            method = "text_layer"
        pages.append(PageRecord(page_number=page.page_number, text=text, method=method))
    return DocumentRecord(
        sha256=sha256,
        original_filename=path.name,
        size_bytes=path.stat().st_size,
        ingested_at=now,
        pages=pages,
    )


def ingest_file(
    path: Path,
    store: DocumentStore,
    processed_dir: Path,
    failed_dir: Path,
    *,
    now: datetime | None = None,
    ocr: OcrFn = ocr_page,
) -> IngestResult:
    """Ingest one inbox file. Never raises for a bad file: it returns status "failed"."""
    now = now or datetime.now(UTC)

    sha256 = file_sha256(path)

    if path.suffix.lower() != ".pdf":
        return record_failure(path, failed_dir, sha256, f"unsupported file type: {path.suffix}")

    if store.contains(sha256):
        if target_path(path, processed_dir, sha256).exists():
            path.unlink()
        else:
            move_into(path, processed_dir, sha256)
        return IngestResult(path.name, sha256, "duplicate")

    try:
        record = build_record(path, sha256, now, ocr=ocr)
    except (ExtractionError, OcrError, ValidationError) as e:
        return record_failure(path, failed_dir, sha256, f"{type(e).__name__}: {e}")

    store.add(record)
    move_into(path, processed_dir, sha256)
    return IngestResult(path.name, sha256, "ingested")


def ingest_photo_set(
    source: Path,
    store: DocumentStore,
    processed_dir: Path,
    failed_dir: Path,
    *,
    now: datetime | None = None,
    photo_ocr: PhotoOcrFn = ocr_photo,
) -> IngestResult:
    """Ingest a photo document: a folder of photos, or one photo file (D-029).

    The pages are photo_pages(source) for a folder, [source] for a single photo; the
    routing in ingest_inbox guarantees there is at least one. Identity is
    photo_set_sha256 of those pages, original_filename is source.name.

    Same three outcomes and the same crash-safe order as ingest_file:
      duplicate  sha256 already stored: remove the source if processed/ has its
                 target_path already, otherwise move it there
      failed     building the record raised OcrError, ValidationError or OSError (Pillow
                 reports a broken image as OSError): record_failure with
                 "<ExceptionName>: <message>"; nothing is stored
      ingested   store.add(record) FIRST, then move the source to processed/
    Never raises for a bad photo; returns the IngestResult.
    """
    now = now or datetime.now(UTC)

    pages = photo_pages(source) if source.is_dir() else [source]

    sha256 = photo_set_sha256(pages)

    if store.contains(sha256):
        if target_path(source, processed_dir, sha256).exists():
            remove(source)
        else:
            move_into(source, processed_dir, sha256)
        return IngestResult(source.name, sha256, "duplicate")

    try:
        record = build_photo_record(pages, source.name, sha256, now, ocr=photo_ocr)
    except (OcrError, ValidationError, OSError) as e:
        return record_failure(source, failed_dir, sha256, f"{type(e).__name__}: {e}")

    store.add(record)
    move_into(source, processed_dir, sha256)
    return IngestResult(source.name, sha256, "ingested")
