"""Ingestion pipeline: inbox file → DocumentRecord in the store → file out of the inbox.

Every file in the inbox ends in exactly one of three states (planning/decisions.md D-022):
  ingested   record stored, file moved to processed/<sha256>.pdf
  duplicate  content already stored, inbox copy removed (or moved, if processed/ lacks it)
  failed     nothing stored, file moved to failed/<sha256><suffix> + a .error.txt reason

Order matters for crash safety: the record is stored BEFORE the file is moved.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from doc_assistant.ingest.hashing import file_sha256
from doc_assistant.ingest.ocr import OcrError, ocr_page
from doc_assistant.ingest.pdf_text import ExtractionError, extract_pages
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


def move_into(path: Path, folder: Path, sha256: str) -> Path:
    """Move ``path`` to ``folder/<sha256><suffix>``, creating the folder. Returns the new path.

    Naming by hash means two different files called "lasku.pdf" never collide.
    """
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{sha256}{path.suffix.lower()}"
    path.replace(target)  # a rename: atomic within one filesystem
    return target


def record_failure(path: Path, failed_dir: Path, sha256: str, reason: str) -> IngestResult:
    """Move a file that could not be ingested to failed/, with a human-readable reason."""
    target = move_into(path, failed_dir, sha256)
    error_file = target.with_name(target.name + ".error.txt")
    error_file.write_text(f"original filename: {path.name}\nreason: {reason}\n", encoding="utf-8")
    return IngestResult(path.name, sha256, "failed", reason)


def ingest_inbox(
    inbox: Path,
    store: DocumentStore,
    processed_dir: Path,
    failed_dir: Path,
    *,
    ocr: OcrFn = ocr_page,
) -> list[IngestResult]:
    """Ingest every visible file in ``inbox`` (sorted by name, so runs are repeatable)."""
    files = sorted(p for p in inbox.iterdir() if p.is_file() and not p.name.startswith("."))
    return [ingest_file(p, store, processed_dir, failed_dir, ocr=ocr) for p in files]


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
        if (processed_dir / f"{sha256}.pdf").exists():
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
