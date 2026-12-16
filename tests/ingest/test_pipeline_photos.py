"""Tests for photo documents in the pipeline: folders, single photos, routing (D-029).

Photo OCR is replaced by a fake so these tests are fast. One test at the end uses real
OCR on the demo lease photos.
"""

import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PIL import Image

from doc_assistant.ingest.ocr import OcrError, tesseract_languages
from doc_assistant.ingest.photos import photo_pages, photo_set_sha256
from doc_assistant.ingest.pipeline import ingest_inbox, ingest_photo_set
from doc_assistant.storage import InMemoryDocumentStore

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)
LEASE = "photos/vuokrasopimus"
INVOICE = "photos/lasku_sahko"


class FakePhotoOcr:
    """Stands in for ocr_photo: returns fixed text and remembers the image sizes it saw."""

    def __init__(self, fail: bool = False) -> None:
        self.sizes: list[tuple[int, int]] = []
        self.fail = fail

    def __call__(self, image: Image.Image) -> str:
        self.sizes.append(image.size)
        if self.fail:
            raise OcrError("tesseract crashed (fake)")
        return f"OCR TEXT {len(self.sizes)}"


@pytest.fixture
def dirs(tmp_path):
    inbox, processed, failed = tmp_path / "inbox", tmp_path / "processed", tmp_path / "failed"
    inbox.mkdir()
    return inbox, processed, failed


@pytest.fixture
def store():
    return InMemoryDocumentStore()


def drop_folder(demo_dir: Path, inbox: Path, folder: str, as_name: str) -> Path:
    """Copy a demo photo folder into the inbox as one document folder."""
    return Path(shutil.copytree(demo_dir / folder, inbox / as_name))


def drop_single_photo(demo_dir: Path, inbox: Path, folder: str, as_name: str) -> Path:
    first = photo_pages(demo_dir / folder)[0]
    return Path(shutil.copy(first, inbox / as_name))


def names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


# --- ingest_photo_set: the three outcomes ------------------------------------------------


def test_folder_becomes_one_document(demo_dir, dirs, store):
    inbox, processed, failed = dirs
    source = drop_folder(demo_dir, inbox, LEASE, "vuokrasopimus")
    expected_sha = photo_set_sha256(photo_pages(source))
    ocr = FakePhotoOcr()

    result = ingest_photo_set(source, store, processed, failed, now=NOW, photo_ocr=ocr)

    assert (result.status, result.sha256, result.filename) == (
        "ingested",
        expected_sha,
        "vuokrasopimus",
    )
    record = store.get(expected_sha)
    assert record.original_filename == "vuokrasopimus"
    assert record.ingested_at == NOW
    assert [p.text for p in record.pages] == ["OCR TEXT 1", "OCR TEXT 2"]
    assert all(w < h for w, h in ocr.sizes)  # both pages reached OCR upright (portrait)
    assert names(inbox) == []
    assert names(processed) == [expected_sha]  # the folder, renamed by hash
    assert names(processed / expected_sha) == ["IMG_4001.jpeg", "IMG_4002.jpeg"]
    assert names(failed) == []


def test_single_photo_is_a_one_page_document(demo_dir, dirs, store):
    inbox, processed, failed = dirs
    source = drop_single_photo(demo_dir, inbox, INVOICE, "IMG_9001.JPG")
    expected_sha = photo_set_sha256([source])

    result = ingest_photo_set(source, store, processed, failed, photo_ocr=FakePhotoOcr())

    assert result.status == "ingested"
    assert len(store.get(expected_sha).pages) == 1
    assert names(processed) == [f"{expected_sha}.jpg"]  # suffix lower-cased, like PDFs


def test_same_folder_again_is_a_duplicate(demo_dir, dirs, store):
    inbox, processed, failed = dirs
    ocr = FakePhotoOcr()
    first = drop_folder(demo_dir, inbox, LEASE, "vuokrasopimus")
    ingest_photo_set(first, store, processed, failed, photo_ocr=ocr)

    again = drop_folder(demo_dir, inbox, LEASE, "sama sopimus uudestaan")  # new name
    result = ingest_photo_set(again, store, processed, failed, photo_ocr=ocr)

    assert result.status == "duplicate"
    assert len(ocr.sizes) == 2  # the duplicate never paid for OCR
    assert names(inbox) == []  # removed: processed/ already has it
    assert len(names(processed)) == 1


def test_duplicate_without_processed_copy_is_moved(demo_dir, dirs, store):
    """Crash recovery: the record was stored but the move never happened."""
    inbox, processed, failed = dirs
    ocr = FakePhotoOcr()
    source = drop_folder(demo_dir, inbox, LEASE, "vuokrasopimus")
    sha = photo_set_sha256(photo_pages(source))
    seed = drop_folder(demo_dir, dirs[0].parent, LEASE, "seed")  # same photos, outside inbox
    ingest_photo_set(seed, store, processed, failed, photo_ocr=ocr)  # store has it now...
    shutil.rmtree(processed / sha)  # ...but processed/ lost the copy

    result = ingest_photo_set(source, store, processed, failed, photo_ocr=ocr)

    assert result.status == "duplicate"
    assert names(processed) == [sha]
    assert names(inbox) == []


def test_ocr_failure_moves_folder_to_failed_and_stores_nothing(demo_dir, dirs, store):
    inbox, processed, failed = dirs
    source = drop_folder(demo_dir, inbox, LEASE, "vuokrasopimus")
    sha = photo_set_sha256(photo_pages(source))

    result = ingest_photo_set(source, store, processed, failed, photo_ocr=FakePhotoOcr(True))

    assert result.status == "failed"
    assert result.reason == "OcrError: tesseract crashed (fake)"
    assert not store.contains(sha)
    assert names(failed) == [sha, f"{sha}.error.txt"]
    error = (failed / f"{sha}.error.txt").read_text(encoding="utf-8")
    assert "original filename: vuokrasopimus" in error
    assert names(inbox) == []
    assert names(processed) == []


class CrashingStore(InMemoryDocumentStore):
    """A store that dies while saving: simulates the power going out mid-ingest."""

    def add(self, record):
        raise RuntimeError("power cut (simulated)")


def test_crash_while_storing_leaves_the_folder_in_the_inbox(demo_dir, dirs):
    """Store FIRST, move second: if storing dies, the photos must still be in the inbox,
    so the next run simply tries again. Moving first would lose track of them."""
    inbox, processed, failed = dirs
    drop_folder(demo_dir, inbox, LEASE, "vuokrasopimus")

    with pytest.raises(RuntimeError, match="power cut"):
        ingest_photo_set(
            inbox / "vuokrasopimus", CrashingStore(), processed, failed, photo_ocr=FakePhotoOcr()
        )

    assert names(inbox) == ["vuokrasopimus"]
    assert names(processed) == []


def test_broken_photo_fails_cleanly(dirs, store):
    inbox, processed, failed = dirs
    folder = inbox / "rikki"
    folder.mkdir()
    (folder / "IMG_1.jpg").write_bytes(b"this is not a jpeg")

    result = ingest_photo_set(folder, store, processed, failed, photo_ocr=FakePhotoOcr())

    assert result.status == "failed"
    assert result.reason.startswith("UnidentifiedImageError:")  # Pillow's OSError subclass
    assert names(inbox) == []


# --- routing in ingest_inbox (worked example) ---------------------------------------------


def test_inbox_routes_pdfs_photos_and_folders(demo_dir, dirs, store):
    inbox, processed, failed = dirs
    shutil.copy(demo_dir / "01_sahkosopimus.pdf", inbox / "a_sopimus.pdf")
    drop_folder(demo_dir, inbox, LEASE, "b_vuokrasopimus")
    drop_single_photo(demo_dir, inbox, INVOICE, "c_lasku.jpeg")
    (inbox / "d_muistiinpano.txt").write_text("not a document")
    (inbox / "e_tyhja").mkdir()  # empty folder: maybe still being copied into
    (inbox / ".DS_Store").write_bytes(b"\0")

    results = ingest_inbox(inbox, store, processed, failed, photo_ocr=FakePhotoOcr())

    assert [(r.filename, r.status) for r in results] == [
        ("a_sopimus.pdf", "ingested"),
        ("b_vuokrasopimus", "ingested"),
        ("c_lasku.jpeg", "ingested"),
        ("d_muistiinpano.txt", "failed"),
    ]
    assert names(inbox) == [".DS_Store", "e_tyhja"]  # left alone


def test_folder_without_photos_fails_with_a_helpful_reason(demo_dir, dirs, store):
    inbox, processed, failed = dirs
    folder = inbox / "pdfs_kansiossa"
    folder.mkdir()
    shutil.copy(demo_dir / "01_sahkosopimus.pdf", folder / "sopimus.pdf")

    (result,) = ingest_inbox(inbox, store, processed, failed, photo_ocr=FakePhotoOcr())

    assert result.status == "failed"
    assert "no photos in folder" in result.reason
    assert names(inbox) == []


def has_finnish_ocr() -> bool:
    try:
        return "fin" in tesseract_languages()
    except OcrError:
        return False


@pytest.mark.skipif(not has_finnish_ocr(), reason="tesseract-ocr-fin missing")
def test_lease_folder_end_to_end_with_real_ocr(demo_dir, dirs, store):
    inbox, processed, failed = dirs
    drop_folder(demo_dir, inbox, LEASE, "vuokrasopimus")

    (result,) = ingest_inbox(inbox, store, processed, failed)

    record = store.get(result.sha256)
    assert "Irtisanomisaika" in record.pages[0].text
    assert "Vesimaksu" in record.pages[1].text  # the sideways page, read upright
