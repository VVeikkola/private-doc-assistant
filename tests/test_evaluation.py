"""Tests for the retrieval evaluation: labels, relevance and the two metrics."""

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from doc_assistant.evaluation import (
    EvalQuery,
    first_relevant_rank,
    is_relevant,
    load_queries,
    mean_reciprocal_rank,
    recall_at_k,
)
from doc_assistant.models import Chunk, SearchHit

ROOT = Path(__file__).resolve().parents[1]
DEMO_SCRIPT = ROOT / "scripts" / "make_demo_docs.py"
QUERY_FILE = ROOT / "eval" / "demo_queries.jsonl"


def query(**fields) -> EvalQuery:
    base = {"id": "q01", "question": "Paljonko vuokra on?", "kind": "paraphrase"}
    return EvalQuery(**{**base, **fields})


def hits(*texts: str) -> list[SearchHit]:
    return [
        SearchHit(
            chunk=Chunk(doc_sha256="a" * 64, page_number=1, chunk_index=i, text=t),
            score=1.0,
        )
        for i, t in enumerate(texts)
    ]


# --- Task 1: a label must be usable -------------------------------------------------------


def test_answerable_query_with_answer_is_valid():
    q = query(must_contain="1 045,00 €")
    assert q.must_contain == "1 045,00 €"


def test_off_topic_without_answer_is_valid():
    assert query(kind="off_topic").must_contain is None


def test_off_topic_with_an_answer_is_rejected():
    with pytest.raises(ValidationError, match="q01"):
        query(kind="off_topic", must_contain="jotain")


def test_answerable_query_without_answer_is_rejected():
    with pytest.raises(ValidationError, match="q01"):
        query(kind="exact")


@pytest.mark.parametrize("blank", ["", "   ", "\n\t"])
def test_blank_answer_is_rejected(blank):
    # "" is a substring of every text: every chunk would count as relevant.
    with pytest.raises(ValidationError, match="q01"):
        query(must_contain=blank)


def test_unknown_field_is_rejected():
    with pytest.raises(ValidationError):
        query(must_contain="x", answer="typo in the field name")


# --- Task 2: relevance and the first relevant rank -----------------------------------------


def test_relevant_when_the_chunk_contains_the_answer():
    q = query(must_contain="KK-77812")
    assert is_relevant("Sopimusnumero KK-77812 Sopimuksen voimassaolo", q)
    assert not is_relevant("Sopimusnumero RE-2025-004581", q)


def test_relevance_ignores_case():
    q = query(must_contain="Sähkö ei sisälly vuokraan")
    assert is_relevant("SÄHKÖ EI SISÄLLY VUOKRAAN.", q)


def test_relevance_ignores_whitespace_differences():
    q = query(must_contain="yksi (1)  kalenterikuukausi")  # two spaces in the label
    assert is_relevant("on yksi (1)\nkalenterikuukausi ja", q)  # a line break in the chunk


def test_off_topic_is_never_relevant():
    q = query(kind="off_topic")
    assert not is_relevant("Milloin auto pitää katsastaa?", q)


def test_first_relevant_rank_counts_from_one():
    q = query(must_contain="vuokra")
    assert first_relevant_rank(hits("lasku", "vakuutus", "vuokra on 850"), q) == 3
    assert first_relevant_rank(hits("vuokra on 850", "lasku"), q) == 1


def test_only_the_first_relevant_hit_counts():
    q = query(must_contain="vuokra")
    assert first_relevant_rank(hits("lasku", "vuokra 1", "vuokra 2"), q) == 2


def test_no_relevant_hit_gives_none():
    q = query(must_contain="vuokra")
    assert first_relevant_rank(hits("lasku", "vakuutus"), q) is None
    assert first_relevant_rank([], q) is None


# --- Task 3: the metrics ------------------------------------------------------------------

RANKS = [1, 3, None, 2]  # four queries: found at 1, found at 3, not found, found at 2


@pytest.mark.parametrize(("k", "expected"), [(1, 0.25), (2, 0.5), (3, 0.75), (10, 0.75)])
def test_recall_at_k(k, expected):
    assert recall_at_k(RANKS, k) == pytest.approx(expected)


def test_rank_equal_to_k_counts():
    assert recall_at_k([3], 3) == 1.0


def test_mrr():
    assert mean_reciprocal_rank(RANKS) == pytest.approx((1 + 1 / 3 + 0 + 1 / 2) / 4)


def test_mrr_of_all_misses_is_zero():
    assert mean_reciprocal_rank([None, None]) == 0.0


@pytest.mark.parametrize("metric", [lambda r: recall_at_k(r, 5), mean_reciprocal_rank])
def test_no_queries_is_an_error(metric):
    with pytest.raises(ValueError, match="no queries"):
        metric([])


def test_recall_k_must_be_positive():
    with pytest.raises(ValueError, match="k must be"):
        recall_at_k(RANKS, 0)


# --- The query file (Claude's loader + task 4: your four queries) --------------------------


def test_loader_rejects_duplicate_ids(tmp_path):
    line = json.dumps({"id": "q01", "question": "x", "kind": "exact", "must_contain": "x"})
    path = tmp_path / "q.jsonl"
    path.write_text(f"{line}\n\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_queries(path)


def demo_text() -> str:
    """All demo documents as one lower-cased, whitespace-normalised string."""
    spec = importlib.util.spec_from_file_location("make_demo_docs", DEMO_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["make_demo_docs"] = module  # dataclasses look their module up while defined
    spec.loader.exec_module(module)
    lines = [line for doc in module.build_docs() for line in module.document_lines(doc)]
    return " ".join(" ".join(lines).split()).casefold()


def test_query_file_has_twenty_queries_of_every_kind():
    queries = load_queries(QUERY_FILE)
    kinds = Counter(q.kind for q in queries)

    assert len(queries) >= 20
    assert all(kinds[k] >= 4 for k in ["exact", "paraphrase", "inflection", "synonym"])
    assert kinds["off_topic"] >= 2


def test_every_answer_exists_in_the_demo_documents():
    # A data quality check on the labels themselves: a typo in must_contain would make a
    # query impossible to pass and silently lower every score.
    text = demo_text()
    for q in load_queries(QUERY_FILE):
        if q.must_contain is not None:
            needle = " ".join(q.must_contain.split()).casefold()
            assert needle in text, f"{q.id}: {q.must_contain!r} is not in any demo document"
