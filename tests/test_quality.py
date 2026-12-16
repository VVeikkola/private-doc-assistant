"""Tests for the token-limit data quality check.

The fake counter is simple arithmetic, so every expected number can be checked by hand:
2 tokens per word + 4 (like the prefix and special tokens). 254 words -> 512 tokens.
"""

import pytest

from doc_assistant.models import Chunk
from doc_assistant.quality import TokenReport, token_report

DOC = "a" * 64


def words(n: int) -> str:
    return " ".join(["sana"] * n)


def chunk(index: int, text: str) -> Chunk:
    return Chunk(doc_sha256=DOC, page_number=1, chunk_index=index, text=text)


class FakeCounter:
    """2 tokens per word + 4; remembers every text it was asked about."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def __call__(self, text: str) -> int:
        self.seen.append(text)
        return 2 * len(text.split()) + 4


def test_report_numbers_for_three_chunks():
    chunks = [chunk(0, words(3)), chunk(1, words(8)), chunk(2, words(43))]  # 10, 20, 90 tokens

    report = token_report(chunks, FakeCounter())

    assert report == TokenReport(
        chunks=3,
        median_tokens=20,  # the middle one; the mean would be 40
        max_tokens=90,
        tokens_per_word=120 / 54,  # all tokens / all words, not a mean of ratios
        over_limit=(),
    )


def test_median_of_an_even_count_is_the_mean_of_the_middle_two():
    chunks = [chunk(i, words(n)) for i, n in enumerate([3, 8, 13, 43])]  # 10, 20, 30, 90

    assert token_report(chunks, FakeCounter()).median_tokens == 25


def test_chunks_over_the_limit_are_listed_in_input_order():
    chunks = [chunk(0, words(300)), chunk(1, words(10)), chunk(2, words(260))]

    report = token_report(chunks, FakeCounter())

    assert report.over_limit == (chunks[0].chunk_id, chunks[2].chunk_id)
    assert report.max_tokens == 604


def test_exactly_the_limit_fits():
    chunks = [chunk(0, words(254)), chunk(1, words(255))]  # 512 and 514 tokens

    assert token_report(chunks, FakeCounter()).over_limit == (chunks[1].chunk_id,)


def test_limit_is_a_parameter():
    chunks = [chunk(0, words(3)), chunk(1, words(8))]  # 10 and 20 tokens

    assert token_report(chunks, FakeCounter(), limit=15).over_limit == (chunks[1].chunk_id,)


def test_counts_each_chunk_once():
    chunks = [chunk(0, words(3)), chunk(1, words(8))]
    counter = FakeCounter()

    token_report(chunks, counter)

    assert counter.seen == [chunks[0].text, chunks[1].text]


def test_works_with_a_one_shot_iterator():
    chunks = [chunk(0, words(3)), chunk(1, words(8))]

    report = token_report(iter(chunks), FakeCounter())  # can be looped over only once

    assert report.chunks == 2
    assert report.max_tokens == 20


def test_no_chunks_is_an_error():
    with pytest.raises(ValueError, match="no chunks"):
        token_report([], FakeCounter())
