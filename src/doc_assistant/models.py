"""Data model: what the system stores about each ingested document.

Pydantic models validate data at the boundary: a record that breaks a rule is rejected
when it is created, instead of ending up in the database. See planning/decisions.md D-019.
"""

from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field


class PageRecord(BaseModel):
    """Text of one page and how it was obtained (lineage)."""

    # frozen: a record never changes after creation. extra="forbid": unknown fields
    # (e.g. a typo like "page_nubmer") are an error instead of being silently ignored.
    model_config = ConfigDict(frozen=True, extra="forbid")

    page_number: int = Field(ge=1)  # 1-based, like citations
    text: str  # may be "" (e.g. OCR found nothing)
    method: Literal["text_layer", "ocr"]  # where the text came from


class DocumentRecord(BaseModel):
    """One ingested file.

    Fields and their rules:
      sha256             the content hash from file_sha256: exactly 64 lowercase hex chars
      original_filename  the name the file had in the inbox; must not be empty
      size_bytes         file size in bytes; 0 or more
      ingested_at        when it was ingested; must include a timezone
      pages              the document's pages (PageRecord); at least one
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    original_filename: str = Field(min_length=1)
    size_bytes: int = Field(ge=0)
    ingested_at: AwareDatetime
    pages: list[PageRecord] = Field(min_length=1)


class Chunk(BaseModel):
    """A piece of one page's text: the unit that is indexed, searched and cited (D-026).

    Fields and their rules:
      doc_sha256   the document's sha256 (same rule as DocumentRecord.sha256)
      page_number  the page the text comes from; 1 or more
      chunk_index  position within that page; 0 or more (0 = first chunk on the page)
      text         the chunk's words joined with single spaces; must not be empty
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)

    @property
    def chunk_id(self) -> str:
        """Stable id: the same document always yields the same ids, so re-indexing is safe."""
        return f"{self.doc_sha256}:{self.page_number}:{self.chunk_index}"


class SearchHit(BaseModel):
    """One search result: a chunk and how well it matched (higher score = better match).

    Scores are only comparable within one search method; hybrid fusion (RRF) uses the
    rank, i.e. the position in the result list, not the score.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk: Chunk
    score: float
