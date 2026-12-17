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
    assert "embedded 3 chunks" in out  # ... and the vectors (the lease is 2 chunks)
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


# --- ask --------------------------------------------------------------------------------


class FakeAnswerer:
    """Answers with fixed text; records the question and the chunks it was given."""

    def __init__(self, text="Sopimusnumero on KK-77812 [1].", error=None):
        self.text, self.error, self.calls = text, error, []

    def answer(self, question, sources):
        from doc_assistant.answering import parse_answer

        self.calls.append((question, list(sources)))
        if self.error:
            raise self.error
        return parse_answer(self.text, sources)


@pytest.fixture
def fake_answerer(monkeypatch):
    holder = {"answerer": FakeAnswerer(), "urls": []}

    def load(llm_url):
        holder["urls"].append(llm_url)
        return holder["answerer"]

    monkeypatch.setattr(cli, "load_answerer", load)
    return holder


def test_ask_prints_the_answer_and_its_cited_source(ingested_db, capsys, fake_answerer):
    capsys.readouterr()
    assert main(["ask", "sopimusnumero KK-77812", "--db", str(ingested_db)]) == 0

    out, err = capsys.readouterr()
    lines = out.splitlines()
    assert lines[0] == "Sopimusnumero on KK-77812 [1]."
    assert "[1] 02_vuokrasopimus.pdf  p. 1" in lines
    assert "prompt answer-v1" in err


def test_ask_gives_k_chunks_to_the_model_default_3(ingested_db, fake_answerer):
    # The test database has only 2 chunks, so the default is checked on the parser.
    assert cli.build_parser().parse_args(["ask", "vuokra"]).k == 3

    main(["ask", "vuokra", "-k", "1", "--db", str(ingested_db)])

    question, sources = fake_answerer["answerer"].calls[0]
    assert question == "vuokra"
    assert len(sources) == 1


def test_ask_uses_the_llm_url(ingested_db, fake_answerer):
    main(["ask", "vuokra", "--llm-url", "http://mac:9000", "--db", str(ingested_db)])

    assert fake_answerer["urls"] == ["http://mac:9000"]


def test_ask_not_found_prints_no_sources(ingested_db, capsys, fake_answerer):
    fake_answerer["answerer"] = FakeAnswerer(text="En löydä vastausta asiakirjoista.")
    capsys.readouterr()

    assert main(["ask", "lemmikit", "--db", str(ingested_db)]) == 0
    assert capsys.readouterr().out == "En löydä vastausta asiakirjoista.\n"


def test_ask_rejected_answer_exits_with_1(ingested_db, capsys, fake_answerer):
    fake_answerer["answerer"] = FakeAnswerer(text="Vuokra on 1 045 € [9].")

    assert main(["ask", "vuokra", "--db", str(ingested_db)]) == 1
    assert "answer was rejected: unknown source" in capsys.readouterr().err


def test_ask_without_llm_server_exits_with_2(ingested_db, capsys, fake_answerer):
    from doc_assistant.answerer import LLMError

    fake_answerer["answerer"] = FakeAnswerer(error=LLMError("cannot reach the LLM server"))

    assert main(["ask", "vuokra", "--db", str(ingested_db)]) == 2
    assert "is llama-server running?" in capsys.readouterr().err


def test_ask_missing_database_exits_with_2(tmp_path, capsys, fake_answerer):
    assert main(["ask", "vuokra", "--db", str(tmp_path / "typo.db")]) == 2
    assert fake_answerer["urls"] == []


# --- chunks: see how a stored document was split ---------------------------------------


def test_chunks_prints_every_chunk_of_a_document_with_page_and_words(ingested_db, capsys):
    assert main(["chunks", "02_vuokrasopimus.pdf", "--db", str(ingested_db)]) == 0
    out = capsys.readouterr().out
    headers = [line for line in out.splitlines() if line.startswith("#")]
    assert len(headers) >= 2
    assert headers[0].startswith("#0  p. 1  ")
    assert "words" in headers[0]
    assert "KK-77812" in out
    assert "Sähkönmyyntisopimus" not in out  # only the one document


def test_chunks_grep_keeps_only_matching_chunks_case_insensitively(ingested_db, capsys):
    main(["chunks", "02_vuokrasopimus.pdf", "--db", str(ingested_db)])
    every = [h for h in capsys.readouterr().out.splitlines() if h.startswith("#")]
    main(["chunks", "02_vuokrasopimus.pdf", "--grep", "KK-77812", "--db", str(ingested_db)])
    matching = [h for h in capsys.readouterr().out.splitlines() if h.startswith("#")]
    assert 1 <= len(matching) < len(every)
    assert set(matching) <= set(every)  # same numbering as the full listing
    main(["chunks", "02_vuokrasopimus.pdf", "--grep", "kk-77812", "--db", str(ingested_db)])
    assert [h for h in capsys.readouterr().out.splitlines() if h.startswith("#")] == matching


def test_chunks_finds_a_document_by_hash_prefix(ingested_db, capsys):
    from doc_assistant.sqlite_store import SqliteDocumentStore

    with SqliteDocumentStore(ingested_db) as store:
        sha = next(h for h in store.hashes() if store.get(h).original_filename.startswith("02"))
    assert main(["chunks", sha[:10], "--db", str(ingested_db)]) == 0
    assert "KK-77812" in capsys.readouterr().out


def test_chunks_unknown_document_exits_with_1_and_lists_names(ingested_db, capsys):
    assert main(["chunks", "nope.pdf", "--db", str(ingested_db)]) == 1
    err = capsys.readouterr().err
    assert "no document 'nope.pdf'" in err
    assert "02_vuokrasopimus.pdf" in err


def test_search_shows_the_chunk_number_that_chunks_lists(ingested_db, capsys):
    main(["search", "KK-77812", "--mode", "keyword", "--db", str(ingested_db)])
    first_hit = capsys.readouterr().out.splitlines()[0]
    assert first_hit.endswith("02_vuokrasopimus.pdf  p. 1  chunk 0")
