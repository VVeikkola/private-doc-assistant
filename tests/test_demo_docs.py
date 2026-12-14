"""Checks that the demo document generator produces what later phases rely on."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "make_demo_docs.py"


@pytest.fixture(scope="module")
def demo_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo")
    subprocess.run([sys.executable, str(SCRIPT), "--out", str(out)], check=True)
    return out


@pytest.fixture(scope="module")
def manifest(demo_dir):
    return json.loads((demo_dir / "manifest.json").read_text(encoding="utf-8"))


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
