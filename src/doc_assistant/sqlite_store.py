"""DocumentStore backed by SQLite: survives restarts (planning/decisions.md D-021).

Same contract as InMemoryDocumentStore (tests/test_storage.py). The sha256 PRIMARY KEY
makes the database itself refuse a second row for the same content.
"""

import sqlite3
from pathlib import Path

from doc_assistant.models import DocumentRecord, PageRecord

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    sha256            TEXT PRIMARY KEY,
    original_filename TEXT NOT NULL,
    size_bytes        INTEGER NOT NULL,
    ingested_at       TEXT NOT NULL      -- ISO 8601 with UTC offset
);

CREATE TABLE IF NOT EXISTS pages (
    sha256      TEXT NOT NULL REFERENCES documents (sha256),
    page_number INTEGER NOT NULL,
    text        TEXT NOT NULL,
    method      TEXT NOT NULL CHECK (method IN ('text_layer', 'ocr')),
    PRIMARY KEY (sha256, page_number)
);
"""


class SqliteDocumentStore:
    """DocumentStore that keeps records in a SQLite file."""

    def __init__(self, db_path: Path | str) -> None:
        self._conn = sqlite3.connect(db_path)
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(SCHEMA)  # IF NOT EXISTS: safe to run on every open

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "SqliteDocumentStore":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def contains(self, sha256: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM documents WHERE sha256 = ?",  # ? = parameter, never an f-string
            (sha256,),
        ).fetchone()
        return row is not None

    def add(self, record: DocumentRecord) -> bool:
        with self._conn:  # transaction: all rows or none
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO documents VALUES (?, ?, ?, ?)",
                (
                    record.sha256,
                    record.original_filename,
                    record.size_bytes,
                    record.ingested_at.isoformat(),
                ),
            )
            if cur.rowcount == 0:  # 0 rows inserted: sha256 already stored
                return False
            self._conn.executemany(
                "INSERT INTO pages VALUES (?, ?, ?, ?)",
                [(record.sha256, p.page_number, p.text, p.method) for p in record.pages],
            )
        return True

    def hashes(self) -> list[str]:
        rows = self._conn.execute("SELECT sha256 FROM documents ORDER BY rowid").fetchall()
        return [sha256 for (sha256,) in rows]  # rowid grows with every insert: oldest first

    def get(self, sha256: str) -> DocumentRecord | None:
        doc = self._conn.execute(
            "SELECT original_filename, size_bytes, ingested_at FROM documents WHERE sha256 = ?",
            (sha256,),
        ).fetchone()
        if doc is None:
            return None
        rows = self._conn.execute(
            "SELECT page_number, text, method FROM pages WHERE sha256 = ? ORDER BY page_number",
            (sha256,),
        ).fetchall()
        filename, size_bytes, ingested_at = doc
        return DocumentRecord(
            sha256=sha256,
            original_filename=filename,
            size_bytes=size_bytes,
            ingested_at=ingested_at,
            pages=[PageRecord(page_number=n, text=t, method=m) for n, t, m in rows],
        )
