"""Data model: what the system stores about each ingested document.

Pydantic models validate data at the boundary: a record that breaks a rule is rejected
when it is created, instead of ending up in the database. See planning/decisions.md D-019.
"""

from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

# --- Worked example (lesson 0003): read this first -------------------------------------


class PageRecord(BaseModel):
    """Text of one page and how it was obtained (lineage)."""

    # frozen: a record never changes after creation. extra="forbid": unknown fields
    # (e.g. a typo like "page_nubmer") are an error instead of being silently ignored.
    model_config = ConfigDict(frozen=True, extra="forbid")

    page_number: int = Field(ge=1)  # 1-based, like citations
    text: str  # may be "" (e.g. OCR found nothing)
    method: Literal["text_layer", "ocr"]  # where the text came from


# --- Your task (lesson 0003) -----------------------------------------------------------


class DocumentRecord(BaseModel):
    """One ingested file.

    Rules (each one is a field you add, with the right constraint):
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
