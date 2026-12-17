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
    assert "Irtisanomisaika" in lease["pages"][1]["text"]  # the notice clauses are on page 2


def test_lease_notice_period_is_a_lead_in_plus_indented_bullets(demo_dir):
    """The real-lease layout of 2026-12-17: the durations sit in bullets that do not
    repeat the word irtisanomisaika, and when the period starts is a separate clause."""
    text = _text(demo_dir / "02_vuokrasopimus.pdf")
    lead_in = text.index("kuinka kauan vuokrasuhde on kestänyt")
    six_months = text.index("kuusi (6) kuukautta")
    assert lead_in < text.index("kolme (3) kuukautta") < six_months
    bullets = text[lead_in:six_months]
    # Each bullet is its own line. pypdf does not give back "•": it reads the marker as
    # "\x7f" (a control character), as real PDFs often do, so do not rely on the glyph.
    item_lines = bullets.splitlines()[1:]
    assert [line[0].isalnum() for line in item_lines] == [False, False]
    assert "irtisanomisaika" not in bullets.split(":", 1)[1].lower()
    assert "lasketaan irtisanomiskuukauden viimeisestä päivästä" in text


def test_lease_photos_show_the_bullets_indented(manifest):
    lease = next(s for s in manifest["photos"] if s["folder"] == "photos/vuokrasopimus")
    lines = "\n".join(p["text"] for p in lease["pages"]).splitlines()
    bullets = [line for line in lines if line.lstrip().startswith("•")]
    assert len(bullets) == 2
    assert all(line.startswith("    • ") for line in bullets)
