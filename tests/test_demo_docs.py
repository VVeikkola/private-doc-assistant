"""Checks that the demo document generator produces what later phases rely on."""

from pathlib import Path

from pypdf import PdfReader


def _text(path: Path) -> str:
    return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)


def test_six_documents_one_scanned(manifest):
    docs = manifest["documents"]
    assert len(docs) == 6
    assert sum(d["scanned"] for d in docs) == 1


def test_text_pdfs_contain_planted_pii(demo_dir, manifest):
    for doc in manifest["documents"]:
        if doc["scanned"]:
            continue
        text = _text(demo_dir / doc["filename"])
        for kind, value in doc["planted_pii"].items():
            assert value in text, f"{doc['filename']}: {kind}={value!r} not extractable"


def test_scanned_pdf_has_no_text_layer(demo_dir, manifest):
    scanned = next(d for d in manifest["documents"] if d["scanned"])
    assert _text(demo_dir / scanned["filename"]).strip() == ""


def test_every_doc_has_hetu_or_iban(manifest):
    for doc in manifest["documents"]:
        assert {"hetu", "iban"} & doc["planted_pii"].keys(), doc["filename"]


def test_photo_sets_are_folders_of_phone_style_jpegs(demo_dir, manifest):
    """Phase 1.5 relies on these: one folder per document, 72 dpi, true text known."""
    from PIL import Image

    sets = manifest["photos"]
    assert {s["folder"] for s in sets} == {"photos/vuokrasopimus", "photos/lasku_sahko"}
    for photo_set in sets:
        for page in photo_set["pages"]:
            with Image.open(demo_dir / photo_set["folder"] / page["file"]) as img:
                assert img.format == "JPEG"
                assert img.info["dpi"] == (72, 72)
                orientation = img.getexif().get(0x0112)
            assert (orientation == 6) is page["exif_rotated"]
            assert page["text"].strip()


def test_lease_photos_are_two_pages_and_one_is_sideways(manifest):
    lease = next(s for s in manifest["photos"] if s["folder"] == "photos/vuokrasopimus")
    assert [p["exif_rotated"] for p in lease["pages"]] == [False, True]
    assert "Irtisanomisaika" in lease["pages"][0]["text"]
