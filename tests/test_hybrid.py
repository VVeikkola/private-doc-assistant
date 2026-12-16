"""Tests for Reciprocal Rank Fusion.

Every expected score is a sum of fractions 1 / (k + rank) and can be checked by hand.
"""

from collections.abc import Sequence

import pytest
from word_hash_embedder import WordHashEmbedder

from doc_assistant.hybrid import RRF_K, hybrid_search, rrf_fuse
from doc_assistant.keyword_index import KeywordIndex
from doc_assistant.models import Chunk, SearchHit
from doc_assistant.vector_index import VectorIndex

DOC = "a" * 64


def chunk(name: str) -> Chunk:
    """A chunk whose text is its name; chunk_index makes the chunk_id unique per name."""
    return Chunk(doc_sha256=DOC, page_number=1, chunk_index=ord(name), text=name)


def ranking(names: str, scores: Sequence[float] | None = None) -> list[SearchHit]:
    """ranking("ABC") = hits for chunks A, B, C in that order (A is rank 1)."""
    scores = scores or [100.0 - i for i in range(len(names))]
    return [SearchHit(chunk=chunk(n), score=s) for n, s in zip(names, scores, strict=True)]


def names(hits: list[SearchHit]) -> str:
    return "".join(h.chunk.text for h in hits)


def test_k_is_the_papers_value():
    assert RRF_K == 60


def test_one_list_keeps_its_order_with_reciprocal_rank_scores():
    fused = rrf_fuse([ranking("ABC")])

    assert names(fused) == "ABC"
    assert [h.score for h in fused] == pytest.approx([1 / 61, 1 / 62, 1 / 63])


def test_a_chunk_in_both_lists_gets_both_contributions():
    fused = rrf_fuse([ranking("AB"), ranking("CA")])

    a = next(h for h in fused if h.chunk.text == "A")
    assert a.score == pytest.approx(1 / 61 + 1 / 62)  # rank 1 in list 1, rank 2 in list 2


def test_second_in_both_lists_beats_first_in_only_one():
    # B is never the best anywhere, but both searches agree it is good.
    fused = rrf_fuse([ranking("ABC"), ranking("DBE")])

    assert names(fused)[0] == "B"
    assert fused[0].score == pytest.approx(2 / 62)


def test_input_scores_are_ignored():
    # BM25 scores are around 10, cosine scores around 0.8: fusing scores would let BM25 win.
    keyword = ranking("AB", scores=[12.5, 11.0])
    vector = ranking("BA", scores=[0.81, 0.80])

    fused = rrf_fuse([keyword, vector])

    assert fused[0].score == pytest.approx(fused[1].score)  # A: 1/61+1/62, B: 1/62+1/61


def test_equal_scores_keep_first_seen_order():
    assert names(rrf_fuse([ranking("A"), ranking("B")])) == "AB"
    assert names(rrf_fuse([ranking("B"), ranking("A")])) == "BA"


def test_hits_carry_the_chunk():
    fused = rrf_fuse([ranking("AB"), ranking("B")])

    assert fused[0].chunk == chunk("B")


def test_limit_cuts_the_fused_list():
    fused = rrf_fuse([ranking("ABC"), ranking("DEF")], limit=4)

    assert names(fused) == "ADBE"  # ranks 1, 1, 2, 2: ties in first-seen order


def test_k_is_a_parameter():
    fused = rrf_fuse([ranking("AB")], k=0)

    assert [h.score for h in fused] == pytest.approx([1.0, 0.5])


def test_no_lists_or_empty_lists_give_nothing():
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], []]) == []


def test_one_empty_list_is_like_a_search_that_found_nothing():
    assert names(rrf_fuse([[], ranking("AB")])) == "AB"


def test_limit_must_be_positive():
    with pytest.raises(ValueError, match="limit"):
        rrf_fuse([ranking("A")], limit=0)


# --- hybrid_search: the wiring around rrf_fuse (2.4b, written by Claude) -----------------


class CountingLoader:
    def __init__(self) -> None:
        self.loads = 0

    def __call__(self):
        self.loads += 1
        return WordHashEmbedder()


@pytest.fixture
def indexes(tmp_path):
    db = tmp_path / "index.db"
    corpus = [
        Chunk(doc_sha256=DOC, page_number=1, chunk_index=0, text="Sopimusnumero KK-77812."),
        Chunk(doc_sha256=DOC, page_number=2, chunk_index=0, text="Vuokra on 850 euroa."),
        Chunk(doc_sha256=DOC, page_number=3, chunk_index=0, text="Kotieläimet sallittu."),
    ]
    with KeywordIndex(db) as keywords:
        keywords.add(corpus)
    with KeywordIndex(db) as keywords, VectorIndex(db, dim=WordHashEmbedder.dim) as vectors:
        yield keywords, vectors, corpus


def test_hybrid_uses_both_searches(indexes):
    keywords, vectors, corpus = indexes
    vectors.embed_missing(WordHashEmbedder())
    loader = CountingLoader()

    hits = hybrid_search("KK-77812", keywords, vectors, loader, k=3)

    assert hits[0].chunk == corpus[0]  # first in both lists
    assert len(hits) == 3  # vector search ranks every chunk, so all three appear
    assert loader.loads == 1


def test_hybrid_without_vectors_is_keyword_only_and_loads_no_model(indexes):
    keywords, vectors, corpus = indexes
    loader = CountingLoader()

    hits = hybrid_search("KK-77812", keywords, vectors, loader, k=3)

    assert [h.chunk for h in hits] == [corpus[0]]
    assert loader.loads == 0


def test_hybrid_k_limits_hits(indexes):
    keywords, vectors, _ = indexes
    vectors.embed_missing(WordHashEmbedder())

    assert len(hybrid_search("vuokra", keywords, vectors, CountingLoader(), k=1)) == 1


def test_hybrid_reads_at_least_k_from_each_search(indexes):
    keywords, vectors, _ = indexes
    vectors.embed_missing(WordHashEmbedder())

    hits = hybrid_search("vuokra", keywords, vectors, CountingLoader(), k=3, depth=1)

    assert len(hits) == 3  # depth is raised to k, or k hits could never be found
