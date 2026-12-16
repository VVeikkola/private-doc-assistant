"""CLI smoke tests: argument handling and real runs over text PDFs (no OCR needed)."""

import shutil

import pytest
from word_hash_embedder import WordHashEmbedder

from doc_assistant import cli
from doc_assistant.cli import main
from doc_assistant.keyword_index import KeywordIndex
from doc_assistant.models import Chunk


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    """CLI tests never load e5: every load_embedder call gets the word-hash fake."""
    loads = []

    def load(models_dir):
        loads.append(models_dir)
        return WordHashEmbedder()

    monkeypatch.setattr(cli, "load_embedder", load)
    return loads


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
    assert "embedded 2 chunks" in out  # ... and the vectors
    assert (tmp_path / "data" / "docs.db").exists()

    shutil.copy(demo_dir / "01_sahkosopimus.pdf", inbox / "kopio.pdf")
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "1 files: 0 ingested, 1 duplicate, 0 failed" in out
    assert "indexed 0 documents, 0 chunks" in out
    assert "embedded 0 chunks" in out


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


def test_keyword_search_without_matches(ingested_db, capsys):
    capsys.readouterr()
    assert main(["search", "kissanruoka", "--mode", "keyword", "--db", str(ingested_db)]) == 0
    assert capsys.readouterr().out == "no matches\n"


def test_hybrid_is_the_default_and_always_returns_nearest_chunks(ingested_db, capsys, fake_model):
    capsys.readouterr()
    fake_model.clear()
    assert main(["search", "kissanruoka", "--db", str(ingested_db)]) == 0
    out = capsys.readouterr().out
    # No keyword matches, but vector search always has nearest neighbours: hybrid never
    # says "no matches" (a relevance cut-off is an open question, D-032).
    assert out.startswith("1. ")
    assert len(fake_model) == 1  # the model was loaded for the query


def test_search_k_limits_hits(ingested_db, capsys):
    capsys.readouterr()
    main(["search", "Matti Meikäläinen", "-k", "1", "--db", str(ingested_db)])
    out = capsys.readouterr().out
    assert "1. " in out
    assert "2. " not in out


def test_search_rejects_k_below_one(ingested_db):
    with pytest.raises(SystemExit):
        main(["search", "vuokra", "-k", "0", "--db", str(ingested_db)])


def test_index_is_a_no_op_after_ingest(ingested_db, capsys, fake_model):
    capsys.readouterr()
    fake_model.clear()
    assert main(["index", "--db", str(ingested_db)]) == 0
    out = capsys.readouterr().out
    assert "indexed 0 documents, 0 chunks" in out
    assert "embedded 0 chunks" in out
    assert fake_model == []  # nothing to embed: the model is not loaded


def test_vector_search_finds_lease_with_file_and_page(ingested_db, capsys):
    capsys.readouterr()
    args = ["search", "vuokrasopimus KK-77812", "--mode", "vector", "--db", str(ingested_db)]
    assert main(args) == 0
    first_hit = capsys.readouterr().out.splitlines()[0]
    assert first_hit.startswith("1. ")
    assert "02_vuokrasopimus.pdf  p. 1" in first_hit


def test_vector_search_uses_the_models_folder(ingested_db, fake_model, tmp_path):
    fake_model.clear()
    models = tmp_path / "my-models"
    main(
        ["search", "vuokra", "--mode", "vector", "--models", str(models), "--db", str(ingested_db)]
    )
    assert fake_model == [models]


def test_keyword_search_does_not_load_the_model(ingested_db, fake_model):
    fake_model.clear()
    main(["search", "vuokra", "--mode", "keyword", "--db", str(ingested_db)])
    assert fake_model == []


def test_hybrid_before_any_vectors_falls_back_to_keywords_with_a_note(tmp_path, capsys):
    db = tmp_path / "docs.db"
    with KeywordIndex(db) as keywords:
        keywords.add(
            [Chunk(doc_sha256="a" * 64, page_number=1, chunk_index=0, text="Vuokra 850 euroa.")]
        )
    assert main(["search", "vuokra", "--db", str(db)]) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("1. ")
    assert "no vectors yet" in captured.err


def test_vector_search_before_any_vectors_says_so(tmp_path, capsys):
    db = tmp_path / "docs.db"
    with KeywordIndex(db):
        pass  # a database with tables but nothing indexed
    assert main(["search", "vuokra", "--mode", "vector", "--db", str(db)]) == 0
    assert "no vectors yet" in capsys.readouterr().out


@pytest.mark.parametrize("command", [["index"], ["search", "vuokra"]])
def test_missing_database_exits_with_2_and_is_not_created(tmp_path, capsys, command):
    db = tmp_path / "typo.db"
    assert main([*command, "--db", str(db)]) == 2
    assert "database not found" in capsys.readouterr().err
    assert not db.exists()
