"""Tests for Reciprocal Rank Fusion.

Every expected score is a sum of fractions 1 / (k + rank) and can be checked by hand.
"""

from collections.abc import Sequence

import pytest

from doc_assistant.hybrid import RRF_K, rrf_fuse
from doc_assistant.models import Chunk, SearchHit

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
