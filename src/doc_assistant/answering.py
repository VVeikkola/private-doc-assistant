"""Answer data model: turn the local LLM's raw text into a validated Answer (phase 3.3).

The model's output is untrusted input (OWASP LLM05:2025 Improper Output Handling): it may
cite a source that was never given ("[3]" with two sources), cite nothing, or be empty.
parse_answer checks the FORMAT of an answer and maps each "[n]" marker to the document and
page of source n, so the citation a user sees always points to a real page.

It does NOT check that the answer is TRUE: a fluent answer with a valid "[1]" can still
misread source 1 (seen on the Mac on 2026-12-17, both models, notice period). That needs an
answer test set (step 3.4).

Sources are numbered from 1 in the prompt: "[1]" is sources[0].
"""

import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from doc_assistant.models import Chunk

# The exact sentence the prompt tells the model to answer with when the sources do not
# contain the answer. Kept here, next to the parser that recognises it.
NOT_FOUND = "En löydä vastausta asiakirjoista."

CITATION_PATTERN = re.compile(r"\[(\d+)\]")  # "[1]", "[12]"; one capturing group: the number


class AnswerFormatError(ValueError):
    """The model's raw output breaks the answer contract (empty, uncited, unknown source)."""


class Citation(BaseModel):
    """One "[n]" marker in an answer, resolved to the source it points to."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_number: int = Field(ge=1)  # the n in "[n]", 1-based like the prompt
    doc_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    page_number: int = Field(ge=1)


class Answer(BaseModel):
    """A validated answer.

    found=False means the sources did not contain the answer; text is then NOT_FOUND.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(min_length=1)
    found: bool
    citations: tuple[Citation, ...] = ()

    @model_validator(mode="after")
    def citations_match_found(self) -> "Answer":
        """Task 1. Three rules:

        - found=True needs at least one citation (an uncited answer cannot be checked).
        - found=False must have no citations (nothing was found, so nothing to point to).
        - no two citations may have the same source_number.
        Raise ValueError with a message saying which rule broke; return self when valid.
        """
        if self.found and not self.citations:
            raise ValueError("found=True but no citations")
        if not self.found and self.citations:
            raise ValueError("found=False but citations present")
        seen = set()
        for citation in self.citations:
            if citation.source_number in seen:
                raise ValueError(f"duplicate citation for source {citation.source_number}")
            seen.add(citation.source_number)
        return self


def cited_numbers(text: str) -> list[int]:
    """Task 2. The numbers of all "[n]" markers in text, in order of first appearance, each
    once.

    "A [2] and B [1], again [2]." -> [2, 1]. Only digits inside square brackets count:
    "[a]", "[ 1 ]" and "(1)" are not citations. "[0]" is returned as 0; deciding that 0 is
    not a valid source is parse_answer's job, not this function's.
    """
    return list(dict.fromkeys(int(n) for n in CITATION_PATTERN.findall(text)))


def _normalize(text: str) -> str:
    """Compare form: whitespace runs -> one space, case folded, no final period."""
    return " ".join(text.split()).casefold().rstrip(".")


def parse_answer(raw: str, sources: Sequence[Chunk]) -> Answer:
    """Task 3. Validate the model's raw text against the sources it was given.

    1. Strip surrounding whitespace. Empty -> AnswerFormatError("empty answer").
    2. If the text is NOT_FOUND, ignoring case, runs of whitespace and a missing final
       period -> Answer(text=NOT_FOUND, found=False).
    3. Otherwise find the cited numbers. None -> AnswerFormatError containing "no citations".
    4. Any number outside 1..len(sources) -> AnswerFormatError containing "unknown source"
       and that number.
    5. Return Answer(text=<stripped text>, found=True, citations=...), one Citation per
       cited number in order of first appearance; [n] is sources[n - 1].
    """
    text = raw.strip()
    if not text:
        raise AnswerFormatError("empty answer")
    if _normalize(text) == _normalize(NOT_FOUND):
        return Answer(text=NOT_FOUND, found=False)
    numbers = cited_numbers(text)
    if not numbers:
        raise AnswerFormatError("no citations")
    citations = []
    for n in numbers:
        if n < 1 or n > len(sources):
            raise AnswerFormatError(f"unknown source {n}")
        chunk = sources[n - 1]
        citations.append(
            Citation(source_number=n, doc_sha256=chunk.doc_sha256, page_number=chunk.page_number)
        )
    return Answer(text=text, found=True, citations=tuple(citations))
