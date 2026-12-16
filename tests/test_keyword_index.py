"""Tests for FTS5 keyword search over chunks."""

import pytest

from doc_assistant.keyword_index import KeywordIndex, to_match_query
from doc_assistant.models import Chunk

LEASE = "a" * 64
INVOICE = "b" * 64
INSURANCE = "c" * 64

# Small fake corpus. BM25 needs a few documents: a word's weight (IDF) depends on how
# many chunks contain it, and in a corpus of two every word is "common".
CORPUS = [
    Chunk(doc_sha256=LEASE, page_number=1, chunk_index=0,
          text="Vuokrasopimus alkaa 1.1.2026. Vuokra on 850 euroa kuukaudessa."),
    Chunk(doc_sha256=LEASE, page_number=2, chunk_index=0,
          text="Irtisanomisaika on kolme kuukautta. Vuokra maksetaan kuun alussa."),
    Chunk(doc_sha256=LEASE, page_number=2, chunk_index=1,
          text="Vuokralainen vastaa sähkösopimuksesta. Vuokra sisältää veden."),
    Chunk(doc_sha256=INVOICE, page_number=1, chunk_index=0,
          text="Lasku. Viitenumero 12345 67890. Eräpäivä 15.2.2026. Saaja Sähkö Oy."),
    Chunk(doc_sha256=INVOICE, page_number=1, chunk_index=1,
          text="Maksa laskuun tilille FI21 1234 5600 0007 85. Sää ei vaikuta laskuun."),
    Chunk(doc_sha256=INSURANCE, page_number=1, chunk_index=0,
          text="Kotivakuutus. Vakuutus saa voimaan maksun jälkeen. Vuokra ei kuulu tähän."),
    Chunk(doc_sha256=INSURANCE, page_number=3, chunk_index=0,
          text="Korvaus vesivahingosta. Omavastuu 150 euroa."),
]  # fmt: skip


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "index.db"


@pytest.fixture
def index(db_path):
    with KeywordIndex(db_path) as idx:
        idx.add(CORPUS)
        yield idx


def ids(hits) -> list[str]:
    return [h.chunk.chunk_id for h in hits]


# --- to_match_query: free text -> safe FTS5 query ----------------------------------------


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("vuokra", '"vuokra"'),
        ("vuokra sopimus", '"vuokra" OR "sopimus"'),
        ("IBAN: FI21?", '"IBAN" OR "FI21"'),  # colon would be a column filter
        ('vuok* "lasku (erä)', '"vuok" OR "lasku" OR "erä"'),  # *, quotes, parentheses
        ("NOT vuokra", '"NOT" OR "vuokra"'),  # operator becomes a plain word
        ("Sää  ja\nräystäs", '"Sää" OR "ja" OR "räystäs"'),  # Finnish letters kept
        ("12345 67890", '"12345" OR "67890"'),  # digits are words too
    ],
)
def test_to_match_query(question, expected):
    assert to_match_query(question) == expected


@pytest.mark.parametrize("question", ["", "   ", "?!: -- ()", '"""'])
def test_question_without_words_gives_empty_query(question):
    assert to_match_query(question) == ""


# --- search ------------------------------------------------------------------------------


def test_exact_number_is_found_with_its_page(index):
    hits = index.search("viitenumero 12345")
    assert hits[0].chunk == CORPUS[3]  # whole Chunk comes back, page and index included
    assert hits[0].chunk.chunk_id == f"{INVOICE}:1:0"


def test_case_does_not_matter(index):
    assert ids(index.search("IRTISANOMISAIKA")) == [CORPUS[1].chunk_id]


def test_umlauts_are_their_own_letters(index):
    """'sää' (weather) and 'saa' (gets) are different words in Finnish."""
    assert ids(index.search("sää")) == [CORPUS[4].chunk_id]
    assert ids(index.search("saa")) == [CORPUS[5].chunk_id]


def test_rare_word_outranks_common_word(index):
    """IDF: 'vuokra' is in many chunks, 'irtisanomisaika' in one, so that chunk wins."""
    hits = index.search("vuokra irtisanomisaika")
    assert hits[0].chunk == CORPUS[1]
    assert len(hits) > 1  # OR: chunks with only 'vuokra' still come after it


def test_results_are_best_first_with_positive_scores(index):
    hits = index.search("vuokra euroa")
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(s > 0 for s in scores)


def test_k_limits_the_number_of_hits(index):
    assert len(index.search("vuokra", k=2)) == 2


@pytest.mark.parametrize("k", [0, -1])
def test_k_below_one_is_rejected(index, k):
    with pytest.raises(ValueError, match="k must be at least 1"):
        index.search("vuokra", k=k)


def test_no_match_gives_empty_list(index):
    assert index.search("kissanruoka") == []


@pytest.mark.parametrize("query", ["", "?!", 'IBAN: "FI21', "vuokra AND", "NEAR(", "*"])
def test_user_text_never_breaks_the_query(index, query):
    index.search(query)  # must not raise sqlite3.OperationalError


# --- add: idempotent and persistent -------------------------------------------------------


def test_adding_the_same_chunks_again_adds_nothing(index):
    assert index.add(CORPUS) == 0
    assert len(index.search("viitenumero")) == 1  # not duplicated in the index


def test_index_survives_reopening(db_path):
    with KeywordIndex(db_path) as idx:
        assert idx.add(CORPUS) == len(CORPUS)
    with KeywordIndex(db_path) as idx:
        assert ids(idx.search("omavastuu")) == [CORPUS[6].chunk_id]


def test_contains_document(index):
    assert index.contains_document(LEASE)
    assert not index.contains_document("d" * 64)


# --- tokenizer choice: what compound words need -------------------------------------------


@pytest.mark.parametrize(
    ("tokenizer", "finds_compound_part"),
    [("unicode61 remove_diacritics 0", False), ("trigram", True)],
)
def test_compound_word_part(db_path, tokenizer, finds_compound_part):
    """'sopimus' inside 'Vuokrasopimus': unicode61 matches whole words only, trigram
    matches any substring of 3+ characters. Measured trade-off: step 2.5."""
    with KeywordIndex(db_path, tokenizer=tokenizer) as idx:
        idx.add(CORPUS)
        found = CORPUS[0].chunk_id in ids(idx.search("sopimus"))
    assert found is finds_compound_part
