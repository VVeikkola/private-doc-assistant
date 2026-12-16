"""Keyword search over chunks: SQLite FTS5 full-text index ranked by BM25 (D-027).

Finds exact words that vector search can miss: reference numbers, IBANs, names.
The index is derived data: it can always be rebuilt from the pages in the store.
"""

import re
import sqlite3
from collections.abc import Iterable
from pathlib import Path

from doc_assistant.models import Chunk, SearchHit

# unicode61 folds case ("Vuokra" = "vuokra"). remove_diacritics 0 keeps ä and ö as their
# own letters: with the default, "sää" (weather) and "saa" (gets) would be the same word.
DEFAULT_TOKENIZER = "unicode61 remove_diacritics 0"

# Shared by every index over chunks (FTS5 here, vectors in vector_index.py): the integer
# id is the key both indexes point to.
CHUNKS_TABLE = """
CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY,     -- rowid: the key FTS5 and the vector index point to
    chunk_id    TEXT NOT NULL UNIQUE,    -- sha256:page:index, stable across re-indexing
    doc_sha256  TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    text        TEXT NOT NULL
);
"""

SCHEMA = (
    CHUNKS_TABLE
    + """
-- External-content FTS5 table: stores only the inverted index, the text stays in chunks.
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, content='chunks', content_rowid='id', tokenize='{tokenizer}'
);
"""
)


def to_match_query(question: str) -> str:
    """Turn free text into a safe FTS5 query: each word in double quotes, joined with OR.

    A word is a run of letters and digits (regex \\w+); everything else is dropped, so
    user text can never act as FTS5 syntax (a colon is a column filter, * a prefix,
    NOT/AND/OR operators). Text with no words gives "".

    'IBAN: FI21?' -> '"IBAN" OR "FI21"'
    """
    words = re.findall(r"\w+", question)
    return " OR ".join(f'"{w}"' for w in words)


class KeywordIndex:
    """FTS5 index of chunks in a SQLite file (can be the same file as the document store)."""

    def __init__(self, db_path: Path | str, tokenizer: str = DEFAULT_TOKENIZER) -> None:
        self._conn = sqlite3.connect(db_path)
        self._conn.executescript(SCHEMA.format(tokenizer=tokenizer))

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "KeywordIndex":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def contains_document(self, doc_sha256: str) -> bool:
        """Return True if at least one chunk of this document is indexed."""
        row = self._conn.execute(
            "SELECT 1 FROM chunks WHERE doc_sha256 = ? LIMIT 1", (doc_sha256,)
        ).fetchone()
        return row is not None

    def add(self, chunks: Iterable[Chunk]) -> int:
        """Index chunks; ones already indexed (same chunk_id) are skipped. Returns how many
        were new."""
        added = 0
        with self._conn:  # transaction: the table and its index never disagree
            for c in chunks:
                cur = self._conn.execute(
                    "INSERT OR IGNORE INTO chunks"
                    " (chunk_id, doc_sha256, page_number, chunk_index, text)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (c.chunk_id, c.doc_sha256, c.page_number, c.chunk_index, c.text),
                )
                if cur.rowcount == 0:  # already indexed
                    continue
                # External content: FTS5 does not see new rows by itself, we add them.
                self._conn.execute(
                    "INSERT INTO chunks_fts (rowid, text) VALUES (?, ?)",
                    (cur.lastrowid, c.text),
                )
                added += 1
        return added

    def search(self, query: str, k: int = 10) -> list[SearchHit]:
        """The k chunks that best match the query's words, best first.

        score is BM25 relevance, higher = better. FTS5 gives it in the hidden column
        `rank` (= bm25()) negated, more negative = better, so flip the sign.
        No words in the query, or no match, gives [].
        Raises ValueError if k < 1 (SQLite would read LIMIT -1 as "no limit").
        """
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        match = to_match_query(query)
        if not match:
            return []
        rows = self._conn.execute(
            "SELECT c.doc_sha256, c.page_number, c.chunk_index, c.text, rank"
            " FROM chunks_fts JOIN chunks AS c ON c.id = chunks_fts.rowid"
            " WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?",
            (match, k),
        ).fetchall()
        return [
            SearchHit(
                chunk=Chunk(
                    doc_sha256=doc_sha256,
                    page_number=page_number,
                    chunk_index=chunk_index,
                    text=text,
                ),
                score=-rank,
            )
            for doc_sha256, page_number, chunk_index, text, rank in rows
        ]
