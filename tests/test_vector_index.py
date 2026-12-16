"""Tests for vector search over chunks (sqlite-vec, cosine distance).

The real model is slow and big, so these tests use a fake embedder with hand-made
4-dimensional vectors: the expected cosine similarities can be worked out on paper.
"""

import pytest

from doc_assistant.keyword_index import KeywordIndex
from doc_assistant.models import Chunk
from doc_assistant.vector_index import VectorIndex

DIM = 4
LEASE = "a" * 64
INVOICE = "b" * 64


def chunk(doc: str, page: int, index: int, text: str) -> Chunk:
    return Chunk(doc_sha256=doc, page_number=page, chunk_index=index, text=text)


# text -> vector. Against the query [1, 0, 0, 0] the cosine similarities are
# notice 1.0, rent 0.6, heat 0.0, water 0.0, invoice -1.0.
VECTORS = {
    "Irtisanomisaika on kolme kuukautta.": [1.0, 0.0, 0.0, 0.0],
    "Vuokra on 850 euroa kuukaudessa.": [0.6, 0.8, 0.0, 0.0],
    "Lämmitys sisältyy vuokraan.": [0.0, 1.0, 0.0, 0.0],
    "Vesi maksetaan erikseen.": [0.0, 0.0, 1.0, 0.0],
    "Lasku erääntyy 15.2.2026.": [-1.0, 0.0, 0.0, 0.0],
}
CORPUS = [
    chunk(LEASE, 2, 0, "Irtisanomisaika on kolme kuukautta."),
    chunk(LEASE, 1, 0, "Vuokra on 850 euroa kuukaudessa."),
    chunk(LEASE, 1, 1, "Lämmitys sisältyy vuokraan."),
    chunk(LEASE, 3, 0, "Vesi maksetaan erikseen."),
    chunk(INVOICE, 1, 0, "Lasku erääntyy 15.2.2026."),
]
NOTICE_QUERY = [1.0, 0.0, 0.0, 0.0]


class FakeEmbedder:
    """Looks vectors up in VECTORS and records every call's texts."""

    dim = DIM

    def __init__(self, fail_on_call: int | None = None, drop_one: bool = False) -> None:
        self.calls: list[list[str]] = []
        self.fail_on_call = fail_on_call
        self.drop_one = drop_one

    def embed_passages(self, texts):
        self.calls.append(list(texts))
        if len(self.calls) == self.fail_on_call:
            raise RuntimeError("model crashed")
        vectors = [VECTORS[t] for t in texts]
        return vectors[:-1] if self.drop_one else vectors

    def embed_query(self, text):
        raise AssertionError("VectorIndex works on vectors; it never embeds the query")


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "index.db"
    with KeywordIndex(path) as keywords:  # the chunks table is filled by the keyword index
        keywords.add(CORPUS)
    return path


@pytest.fixture
def vectors(db_path):
    with VectorIndex(db_path, dim=DIM) as idx:
        yield idx


@pytest.fixture
def embedded(vectors):
    vectors.embed_missing(FakeEmbedder())
    return vectors


# --- Task 1: embed_missing ---------------------------------------------------------------


def test_embed_missing_embeds_every_chunk_once(vectors):
    embedder = FakeEmbedder()

    assert vectors.embed_missing(embedder) == 5
    assert vectors.count() == 5
    texts = [t for call in embedder.calls for t in call]
    assert texts == [c.text for c in CORPUS]  # raw chunk texts, in id order


def test_second_run_does_nothing(vectors):
    vectors.embed_missing(FakeEmbedder())
    embedder = FakeEmbedder()

    assert vectors.embed_missing(embedder) == 0
    assert embedder.calls == []  # the model is not even called
    assert vectors.count() == 5


def test_only_new_chunks_are_embedded(db_path):
    with VectorIndex(db_path, dim=DIM) as idx:
        idx.embed_missing(FakeEmbedder())
    with KeywordIndex(db_path) as keywords:
        keywords.add([chunk(INVOICE, 2, 0, "Vesi maksetaan erikseen.")])
    embedder = FakeEmbedder()

    with VectorIndex(db_path, dim=DIM) as idx:
        assert idx.embed_missing(embedder) == 1
        assert idx.count() == 6
    assert embedder.calls == [["Vesi maksetaan erikseen."]]


def test_texts_go_in_batches(vectors):
    embedder = FakeEmbedder()

    vectors.embed_missing(embedder, batch_size=2)

    assert [len(call) for call in embedder.calls] == [2, 2, 1]


def test_crash_keeps_finished_batches_and_next_run_continues(vectors):
    with pytest.raises(RuntimeError):
        vectors.embed_missing(FakeEmbedder(fail_on_call=2), batch_size=2)
    assert vectors.count() == 2  # batch 1 was committed before batch 2 failed

    embedder = FakeEmbedder()
    assert vectors.embed_missing(embedder, batch_size=2) == 3
    assert vectors.count() == 5
    assert embedder.calls[0] == [CORPUS[2].text, CORPUS[3].text]


def test_wrong_number_of_vectors_is_an_error_and_stores_nothing(vectors):
    with pytest.raises(ValueError):  # noqa: PT011 -- the message is the implementer's choice
        vectors.embed_missing(FakeEmbedder(drop_one=True))
    assert vectors.count() == 0


def test_batch_size_must_be_positive(vectors):
    with pytest.raises(ValueError, match="batch_size"):
        vectors.embed_missing(FakeEmbedder(), batch_size=0)


# --- Task 2: search ----------------------------------------------------------------------


def test_nearest_chunk_first_with_cosine_score(embedded):
    hits = embedded.search(NOTICE_QUERY, k=2)

    assert [h.chunk.text for h in hits] == [CORPUS[0].text, CORPUS[1].text]
    assert hits[0].score == pytest.approx(1.0, abs=1e-6)
    assert hits[1].score == pytest.approx(0.6, abs=1e-6)  # float32 storage: not exact


def test_opposite_vector_comes_last_with_negative_score(embedded):
    hits = embedded.search(NOTICE_QUERY, k=5)

    assert len(hits) == 5
    assert hits[-1].chunk.doc_sha256 == INVOICE
    assert hits[-1].score == pytest.approx(-1.0, abs=1e-6)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_hit_carries_the_chunk_for_citation(embedded):
    best = embedded.search(NOTICE_QUERY, k=1)[0]

    assert best.chunk == CORPUS[0]  # document, page, index and text: what an answer cites


def test_k_larger_than_index_returns_everything(embedded):
    assert len(embedded.search(NOTICE_QUERY, k=50)) == 5


def test_empty_index_returns_nothing(vectors):
    assert vectors.search(NOTICE_QUERY, k=3) == []


def test_k_must_be_positive(embedded):
    with pytest.raises(ValueError, match="k must be"):
        embedded.search(NOTICE_QUERY, k=0)


def test_vectors_survive_reopening(db_path):
    with VectorIndex(db_path, dim=DIM) as idx:
        idx.embed_missing(FakeEmbedder())

    with VectorIndex(db_path, dim=DIM) as idx:
        assert idx.search(NOTICE_QUERY, k=1)[0].chunk == CORPUS[0]
