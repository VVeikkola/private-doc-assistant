"""CLI smoke tests: argument handling and real runs over text PDFs (no OCR needed)."""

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
    out = capsys.readouterr().out
    assert "2 files: 2 ingested, 0 duplicate, 0 failed" in out
    assert "indexed 2 documents" in out  # ingest also brings the search index up to date
    assert (tmp_path / "data" / "docs.db").exists()

    shutil.copy(demo_dir / "01_sahkosopimus.pdf", inbox / "kopio.pdf")
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "1 files: 0 ingested, 1 duplicate, 0 failed" in out
    assert "indexed 0 documents, 0 chunks" in out


@pytest.fixture
def ingested_db(demo_dir, tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    for name in ["01_sahkosopimus.pdf", "02_vuokrasopimus.pdf"]:
        shutil.copy(demo_dir / name, inbox / name)
    db = tmp_path / "docs.db"
    main([
        "ingest",
        "--inbox", str(inbox),
        "--processed", str(tmp_path / "processed"),
        "--failed", str(tmp_path / "failed"),
        "--db", str(db),
    ])  # fmt: skip
    return db


def test_search_finds_contract_number_with_file_and_page(ingested_db, capsys):
    capsys.readouterr()  # drop the ingest output
    assert main(["search", "sopimusnumero KK-77812", "--db", str(ingested_db)]) == 0
    first_hit = capsys.readouterr().out.splitlines()[0]
    assert first_hit.startswith("1. ")
    assert "02_vuokrasopimus.pdf  p. 1" in first_hit


def test_search_without_matches(ingested_db, capsys):
    capsys.readouterr()
    assert main(["search", "kissanruoka", "--db", str(ingested_db)]) == 0
    assert capsys.readouterr().out == "no matches\n"


def test_search_k_limits_hits(ingested_db, capsys):
    capsys.readouterr()
    main(["search", "Matti Meikäläinen", "-k", "1", "--db", str(ingested_db)])
    out = capsys.readouterr().out
    assert "1. " in out
    assert "2. " not in out


def test_search_rejects_k_below_one(ingested_db):
    with pytest.raises(SystemExit):
        main(["search", "vuokra", "-k", "0", "--db", str(ingested_db)])


def test_index_is_a_no_op_after_ingest(ingested_db, capsys):
    capsys.readouterr()
    assert main(["index", "--db", str(ingested_db)]) == 0
    assert "indexed 0 documents, 0 chunks" in capsys.readouterr().out


@pytest.mark.parametrize("command", [["index"], ["search", "vuokra"]])
def test_missing_database_exits_with_2_and_is_not_created(tmp_path, capsys, command):
    db = tmp_path / "typo.db"
    assert main([*command, "--db", str(db)]) == 2
    assert "database not found" in capsys.readouterr().err
    assert not db.exists()
