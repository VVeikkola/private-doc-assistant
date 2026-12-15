"""CLI smoke tests: argument handling and one real run over text PDFs (no OCR needed)."""

import shutil

import pytest

from doc_assistant.cli import main


def test_missing_inbox_exits_with_2(tmp_path, capsys):
    assert main(["ingest", "--inbox", str(tmp_path / "nope")]) == 2
    assert "inbox folder not found" in capsys.readouterr().err


def test_unknown_command_is_rejected():
    with pytest.raises(SystemExit):
        main(["explode"])


def test_ingest_text_pdfs_then_run_again(demo_dir, tmp_path, capsys):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    for name in ["01_sahkosopimus.pdf", "02_vuokrasopimus.pdf"]:
        shutil.copy(demo_dir / name, inbox / name)
    args = [
        "ingest",
        "--inbox", str(inbox),
        "--processed", str(tmp_path / "processed"),
        "--failed", str(tmp_path / "failed"),
        "--db", str(tmp_path / "data" / "docs.db"),
    ]  # fmt: skip

    assert main(args) == 0
    assert "2 files: 2 ingested, 0 duplicate, 0 failed" in capsys.readouterr().out
    assert (tmp_path / "data" / "docs.db").exists()

    shutil.copy(demo_dir / "01_sahkosopimus.pdf", inbox / "kopio.pdf")
    assert main(args) == 0
    assert "1 files: 0 ingested, 1 duplicate, 0 failed" in capsys.readouterr().out
