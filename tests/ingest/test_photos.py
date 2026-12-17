"""Tests for phone photos as documents (D-029)."""

import hashlib
import shutil
from datetime import UTC, datetime

import pytest
from PIL import Image

from doc_assistant.ingest.hashing import file_sha256
from doc_assistant.ingest.ocr import OcrError, tesseract_languages
from doc_assistant.ingest.photos import (
    build_photo_record,
    load_photo,
    photo_pages,
    photo_set_sha256,
)

EXIF_ORIENTATION = 0x0112
NOW = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)
DARK = 60  # the marker is black; anything below this counts as "the marker is here"


def upright_page(width: int = 40, height: int = 60) -> Image.Image:
    """A small portrait 'page': white, with a black marker in the TOP-LEFT corner."""
    img = Image.new("RGB", (width, height), "white")
    img.paste((0, 0, 0), (0, 0, 10, 10))
    return img


def marker_is_top_left(img: Image.Image) -> bool:
    return img.convert("L").getpixel((3, 3)) < DARK


def save_like_a_phone(img: Image.Image, path, *, sideways: bool = False, second_frame=None):
    """JPEG as phones write it: maybe sideways pixels + EXIF 6, maybe an MPO second frame."""
    exif = Image.Exif()
    if sideways:
        img = img.transpose(Image.Transpose.ROTATE_90)  # pixels stored on their side
        exif[EXIF_ORIENTATION] = 6  # "turn 90° clockwise to display upright"
    options = {"quality": 95, "exif": exif} if sideways else {"quality": 95}
    if second_frame is None:
        img.save(path, "JPEG", **options)
    else:
        img.save(path, "MPO", save_all=True, append_images=[second_frame], **options)
    return path


# --- load_photo: frame 1, EXIF applied, RGB ----------------------------------------------


def test_upright_photo_comes_back_as_is(tmp_path):
    img = load_photo(save_like_a_phone(upright_page(), tmp_path / "a.jpg"))
    assert img.size == (40, 60)
    assert marker_is_top_left(img)


def test_sideways_photo_is_turned_upright(tmp_path):
    path = save_like_a_phone(upright_page(), tmp_path / "a.jpg", sideways=True)
    with Image.open(path) as raw:
        assert raw.size == (60, 40)  # stored sideways: landscape pixels
    img = load_photo(path)
    assert img.size == (40, 60)  # portrait again
    assert marker_is_top_left(img)  # and the right way round, not upside down


def test_only_the_first_frame_of_an_mpo_is_the_page(tmp_path):
    gain_map = Image.new("RGB", (20, 30), (40, 40, 40))  # small, dark: like an HDR gain map
    path = save_like_a_phone(upright_page(), tmp_path / "a.jpg", second_frame=gain_map)
    with Image.open(path) as raw:
        assert (raw.format, raw.n_frames) == ("MPO", 2)
    img = load_photo(path)
    assert img.size == (40, 60)
    assert marker_is_top_left(img)


def test_sideways_mpo_like_the_real_iphone_files(tmp_path):
    """The exact combination found on the Mac: MPO, 2 frames, EXIF orientation 6."""
    gain_map = Image.new("RGB", (30, 20), (40, 40, 40))
    path = save_like_a_phone(
        upright_page(), tmp_path / "a.jpeg", sideways=True, second_frame=gain_map
    )
    with Image.open(path) as raw:
        assert (raw.format, raw.n_frames, raw.getexif()[EXIF_ORIENTATION]) == ("MPO", 2, 6)
    img = load_photo(path)
    assert img.size == (40, 60)
    assert marker_is_top_left(img)


def test_png_with_transparency_becomes_rgb(tmp_path):
    path = tmp_path / "a.png"
    Image.new("RGBA", (40, 60), (255, 255, 255, 0)).save(path)
    assert load_photo(path).mode == "RGB"


def test_photo_stays_usable_after_the_file_is_gone(tmp_path):
    """Pillow loads lazily: an image returned from inside `with Image.open(...)` must be
    fully loaded, or reading its pixels later fails on a closed file."""
    path = save_like_a_phone(upright_page(), tmp_path / "a.jpg")
    img = load_photo(path)
    path.unlink()
    assert marker_is_top_left(img)


def test_demo_lease_page_two_is_portrait_after_loading(demo_dir, manifest):
    lease = next(s for s in manifest["photos"] if s["folder"] == "photos/vuokrasopimus")
    sideways = next(p for p in lease["pages"] if p["exif_rotated"])
    img = load_photo(demo_dir / lease["folder"] / sideways["file"])
    assert img.width < img.height


# --- photo_set_sha256: identity of a multi-file document ---------------------------------


@pytest.fixture
def two_photos(tmp_path):
    first = save_like_a_phone(upright_page(), tmp_path / "IMG_1.jpg")
    second = save_like_a_phone(upright_page(50, 70), tmp_path / "IMG_2.jpg")
    return first, second


def test_set_hash_is_the_hash_of_the_file_hashes(two_photos):
    first, second = two_photos
    joined = f"{file_sha256(first)}\n{file_sha256(second)}"
    assert photo_set_sha256([first, second]) == hashlib.sha256(joined.encode()).hexdigest()


def test_page_order_changes_the_identity(two_photos):
    first, second = two_photos
    assert photo_set_sha256([first, second]) != photo_set_sha256([second, first])


def test_file_names_do_not_change_the_identity(two_photos, tmp_path):
    first, second = two_photos
    copies = tmp_path / "copies"
    copies.mkdir()
    a, b = shutil.copy(first, copies / "sivu_a.jpeg"), shutil.copy(second, copies / "x.JPG")
    assert photo_set_sha256([a, b]) == photo_set_sha256([first, second])


def test_single_photo_has_a_set_hash_too(two_photos):
    digest = photo_set_sha256([two_photos[0]])
    assert len(digest) == 64
    assert digest == photo_set_sha256([two_photos[0]])  # deterministic


def test_empty_set_is_rejected():
    with pytest.raises(ValueError, match="at least one"):
        photo_set_sha256([])


# --- photo_pages (worked example) --------------------------------------------------------


def test_photo_pages_in_name_order_and_only_photos(tmp_path):
    save_like_a_phone(upright_page(), tmp_path / "IMG_3979.jpeg")
    save_like_a_phone(upright_page(), tmp_path / "IMG_3977.JPG")
    upright_page().save(tmp_path / "IMG_3978.png")
    (tmp_path / "notes.txt").write_text("not a page")
    (tmp_path / ".DS_Store").write_bytes(b"\0")
    (tmp_path / "subfolder").mkdir()
    assert [p.name for p in photo_pages(tmp_path)] == [
        "IMG_3977.JPG",
        "IMG_3978.png",
        "IMG_3979.jpeg",
    ]


# --- build_photo_record (worked example) -------------------------------------------------


def test_build_photo_record_with_fake_ocr(two_photos):
    first, second = two_photos
    seen = []

    def fake_ocr(img: Image.Image) -> str:
        seen.append(img.size)
        return f"sivu {len(seen)}"

    sha = photo_set_sha256([first, second])
    record = build_photo_record([first, second], "vuokrasopimus", sha, NOW, ocr=fake_ocr)
    assert record.original_filename == "vuokrasopimus"
    assert record.size_bytes == first.stat().st_size + second.stat().st_size
    assert [(p.page_number, p.text, p.method) for p in record.pages] == [
        (1, "sivu 1", "ocr"),
        (2, "sivu 2", "ocr"),
    ]
    assert seen == [(40, 60), (50, 70)]  # OCR got upright, loaded images in page order


def has_finnish_ocr() -> bool:
    try:
        return "fin" in tesseract_languages()
    except OcrError:
        return False


@pytest.mark.skipif(not has_finnish_ocr(), reason="tesseract-ocr-fin missing")
def test_demo_lease_photos_end_to_end_with_real_ocr(demo_dir, manifest):
    lease = next(s for s in manifest["photos"] if s["folder"] == "photos/vuokrasopimus")
    paths = photo_pages(demo_dir / lease["folder"])
    record = build_photo_record(paths, "vuokrasopimus", photo_set_sha256(paths), NOW)
    assert len(record.pages) == 2
    assert "Vesimaksu" in record.pages[0].text
    assert "Irtisanomisaika" in record.pages[1].text  # the sideways page reads correctly
