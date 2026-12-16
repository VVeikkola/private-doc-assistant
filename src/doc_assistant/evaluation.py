"""Retrieval evaluation: a labelled query set, relevance, recall@k and MRR (D-033).

Relevance is judged by ANSWER TEXT, not by chunk id: a hit is relevant when its chunk
contains the query's `must_contain` string. Chunk ids change whenever chunk size or overlap
changes (D-026), and those are exactly the settings this evaluation is for, so labels tied
to chunk ids would break the moment they are needed. TREC-8 QA judged answer strings the
same way (Voorhees 1999).

The query set is FAKE data about the demo documents (scripts/make_demo_docs.py): it is
committed, reproducible and can be run on any machine, including the Mac.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from doc_assistant.models import SearchHit

QueryKind = Literal["exact", "paraphrase", "inflection", "synonym", "off_topic"]


class EvalQuery(BaseModel):
    """One labelled question. off_topic = the documents do not answer it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^q\d{2}$")
    question: str = Field(min_length=1)
    kind: QueryKind
    must_contain: str | None = None  # text a relevant chunk contains; None for off_topic
    note: str = ""  # why this query is in the set

    @model_validator(mode="after")
    def answer_matches_kind(self) -> "EvalQuery":
        """Task 1. A label must be usable:

        - off_topic has no answer: must_contain must be None.
        - every other kind needs an answer: must_contain must be set and contain at least
          one non-whitespace character ("" or "  " would be "found" in every chunk).
        Raise ValueError with a message naming the query id; return self when valid.
        """
        must_contain = self.must_contain
        if self.kind == "off_topic":
            if must_contain is not None:
                raise ValueError(f"{self.id}: off_topic query must have no answer")
        else:
            if must_contain is None or not must_contain.strip():
                raise ValueError(f"{self.id}: {self.kind} query must have a non-empty answer")
        return self


def load_queries(path: Path | str) -> list[EvalQuery]:
    """Read a JSON Lines file (one query object per line, blank lines skipped).

    Raises ValueError on a duplicate id: two labels for "q07" would make results ambiguous.
    """
    queries: list[EvalQuery] = []
    seen: set[str] = set()
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        query = EvalQuery.model_validate(json.loads(line))
        if query.id in seen:
            raise ValueError(f"line {line_number}: duplicate query id {query.id}")
        seen.add(query.id)
        queries.append(query)
    return queries


def is_relevant(chunk_text: str, query: EvalQuery) -> bool:
    """Task 2. Does this chunk answer the query?

    True when query.must_contain occurs in chunk_text, ignoring case (use str.casefold)
    and ignoring differences in whitespace (runs of spaces, tabs and newlines count as one
    space, on both sides). An off_topic query has no relevant chunks: always False.
    """
    if query.kind == "off_topic":
        return False
    # Normalize whitespace and case for both chunk_text and query.must_contain
    normalized_chunk = " ".join(chunk_text.split()).casefold()
    normalized_answer = " ".join(query.must_contain.split()).casefold()
    return normalized_answer in normalized_chunk


def first_relevant_rank(hits: Sequence[SearchHit], query: EvalQuery) -> int | None:
    """Task 2. The rank (1 = best) of the first relevant hit, or None if no hit is relevant."""
    for rank, hit in enumerate(hits, start=1):
        if is_relevant(hit.chunk.text, query):
            return rank
    return None


def recall_at_k(ranks: Sequence[int | None], k: int) -> float:
    """Task 3. Share of queries whose first relevant hit is within the top k (0.0-1.0).

    ranks has one entry per query: first_relevant_rank's result (None = not found).
    Raises ValueError if ranks is empty or k < 1.
    """
    if not ranks:
        raise ValueError("no queries to evaluate")
    if k < 1:
        raise ValueError("k must be at least 1")
    relevant_within_k = sum(1 for rank in ranks if rank is not None and rank <= k)
    return relevant_within_k / len(ranks)


def mean_reciprocal_rank(ranks: Sequence[int | None]) -> float:
    """Task 3. Mean over queries of 1 / rank of the first relevant hit; None counts as 0.

    Raises ValueError if ranks is empty.
    """
    if not ranks:
        raise ValueError("no queries to evaluate")
    total_reciprocal = sum(1 / rank for rank in ranks if rank is not None)
    return total_reciprocal / len(ranks)
