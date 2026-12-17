"""Tests for the Answer data model and parse_answer (phase 3.3).

The raw answers below are fake, but shaped like the real outputs of Gemma 4 E4B and
Qwen3.5-4B on the Mac (2026-12-17): Finnish text, "[n]" markers, and the NOT_FOUND sentence.
"""

import pytest
from pydantic import ValidationError

from doc_assistant.answering import (
    NOT_FOUND,
    Answer,
    AnswerFormatError,
    Citation,
    cited_numbers,
    parse_answer,
)
from doc_assistant.models import Chunk

LEASE = "a" * 64
POWER = "b" * 64

# What the prompt calls [1] and [2]: the lease on page 1, the electricity contract on page 2.
SOURCES = [
    Chunk(doc_sha256=LEASE, page_number=1, chunk_index=0, text="Irtisanomisaika: ..."),
    Chunk(doc_sha256=POWER, page_number=2, chunk_index=3, text="Sopimuskausi ..."),
]


def citation(n: int, doc: str = LEASE, page: int = 1) -> Citation:
    return Citation(source_number=n, doc_sha256=doc, page_number=page)


# --- Task 1: the Answer validator ------------------------------------------------------


def test_found_answer_with_citation_is_valid():
    answer = Answer(text="Yksi kuukausi [1].", found=True, citations=(citation(1),))

    assert answer.found
    assert answer.citations[0].source_number == 1


def test_not_found_answer_without_citations_is_valid():
    answer = Answer(text=NOT_FOUND, found=False)

    assert answer.citations == ()


def test_found_answer_without_citations_is_rejected():
    with pytest.raises(ValidationError, match="citation"):
        Answer(text="Yksi kuukausi.", found=True)


def test_not_found_answer_with_citations_is_rejected():
    with pytest.raises(ValidationError, match="citation"):
        Answer(text=NOT_FOUND, found=False, citations=(citation(1),))


def test_duplicate_source_numbers_are_rejected():
    with pytest.raises(ValidationError, match="duplicate"):
        Answer(text="A [1] B [1]", found=True, citations=(citation(1), citation(1)))


def test_answer_text_must_not_be_empty():
    with pytest.raises(ValidationError):
        Answer(text="", found=False)


def test_citation_numbers_start_from_one():
    with pytest.raises(ValidationError):
        citation(0)


# --- Task 2: cited_numbers ------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Yksi kuukausi [1].", [1]),
        ("A [2] ja B [1].", [2, 1]),  # order of first appearance, not sorted
        ("A [2], B [1], taas [2].", [2, 1]),  # each number once
        ("A [1][2].", [1, 2]),  # markers next to each other
        ("Lähde [12].", [12]),  # more than one digit
        ("Ei lähteitä.", []),
        ("[a] [ 1 ] (1) 1.", []),  # not citations
        ("Lähde [0].", [0]),  # returned as is: parse_answer rejects it
    ],
)
def test_cited_numbers(text, expected):
    assert cited_numbers(text) == expected


# --- Task 3: parse_answer -------------------------------------------------------------


def test_parses_a_cited_answer_and_resolves_the_source():
    answer = parse_answer("  Vuokralaisen irtisanomisaika on yksi kuukausi [1].\n", SOURCES)

    assert answer.found
    assert answer.text == "Vuokralaisen irtisanomisaika on yksi kuukausi [1]."
    assert answer.citations == (citation(1, LEASE, 1),)


def test_marker_n_points_to_source_n_minus_one():
    answer = parse_answer("Sopimus päättyy 31.3.2027 [2].", SOURCES)

    assert answer.citations == (citation(2, POWER, 2),)


def test_citations_keep_the_order_of_first_appearance():
    answer = parse_answer("A [2]. B [1]. C [2].", SOURCES)

    assert [c.source_number for c in answer.citations] == [2, 1]


@pytest.mark.parametrize(
    "raw",
    [
        NOT_FOUND,
        "  en löydä vastausta asiakirjoista.  ",
        "En löydä vastausta asiakirjoista",  # no final period
        "En löydä vastausta\nasiakirjoista.",  # line break from the model
    ],
)
def test_not_found_sentence_gives_a_not_found_answer(raw):
    answer = parse_answer(raw, SOURCES)

    assert answer == Answer(text=NOT_FOUND, found=False)


@pytest.mark.parametrize("raw", ["", "   \n "])
def test_empty_output_is_an_error(raw):
    # Gemma with --reasoning auto returned empty content after spending all its tokens.
    with pytest.raises(AnswerFormatError, match="empty"):
        parse_answer(raw, SOURCES)


def test_uncited_answer_is_an_error():
    with pytest.raises(AnswerFormatError, match="no citations"):
        parse_answer("Vuokralaisen irtisanomisaika on yksi kuukausi.", SOURCES)


@pytest.mark.parametrize("n", [0, 3, 10])
def test_citation_outside_the_sources_is_an_error(n):
    with pytest.raises(AnswerFormatError, match=rf"unknown source.*\b{n}\b"):
        parse_answer(f"Yksi kuukausi [{n}].", SOURCES)


def test_one_unknown_source_rejects_the_whole_answer():
    with pytest.raises(AnswerFormatError, match="unknown source"):
        parse_answer("Yksi kuukausi [1], kolme kuukautta [3].", SOURCES)


def test_answer_format_error_is_a_value_error():
    # Callers that catch ValueError (e.g. a CLI) also catch format errors.
    assert issubclass(AnswerFormatError, ValueError)


def test_a_valid_format_does_not_mean_a_true_answer():
    # The wrong answer from the Mac: the landlord's conditions attached to the tenant.
    # The format is fine, so it parses; catching THIS needs the answer test set (3.4).
    wrong = (
        "Vuokralaisen irtisanomisaika on kuusi (6) kuukautta, "
        "jos vuokrasuhde on kestänyt vähintään vuoden [1]."
    )

    assert parse_answer(wrong, SOURCES).found
