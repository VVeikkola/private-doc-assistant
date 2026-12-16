"""Vector search over chunks: embeddings in a sqlite-vec vec0 table (D-025, D-030).

Finds chunks by meaning, where keyword search (keyword_index.py) needs the exact word form:
"irtisanomisaika" finds a chunk that says "Irtisanomisajan".

Vectors are derived data, like the FTS5 index: they live in the same SQLite file, keyed by
chunks.id, and embed_missing() catches up on chunks that have no vector yet (same rule as
index_new_documents, D-028).
"""

import sqlite3
from collections.abc import Sequence
from pathlib import Path

import sqlite_vec

from doc_assistant.embeddings import Embedder
from doc_assistant.keyword_index import CHUNKS_TABLE
from doc_assistant.models import Chunk, SearchHit

# distance_metric=cosine: distance = 1 - cosine similarity, so 0 = same direction,
# 1 = unrelated (orthogonal), 2 = opposite. The rowid is chunks.id.
VECTOR_TABLE = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
    embedding float[{dim}] distance_metric=cosine
);
"""


def to_blob(vector: Sequence[float]) -> bytes:
    """sqlite-vec stores a vector as raw little-endian float32 bytes."""
    return sqlite_vec.serialize_float32(list(vector))


class VectorIndex:
    """Chunk embeddings in a SQLite file (the same file as the keyword index)."""

    def __init__(self, db_path: Path | str, dim: int) -> None:
        self._conn = sqlite3.connect(db_path)
        # sqlite-vec is a loadable SQLite extension: allow loading just for this call.
        self._conn.enable_load_extension(True)
        sqlite_vec.load(self._conn)
        self._conn.enable_load_extension(False)
        self._conn.executescript(CHUNKS_TABLE + VECTOR_TABLE.format(dim=dim))
        self.dim = dim

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "VectorIndex":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def count(self) -> int:
        """How many chunks have a vector."""
        return self._conn.execute("SELECT count(*) FROM chunks_vec").fetchone()[0]

    def missing_count(self) -> int:
        """How many chunks have no vector yet (cheap: no model needed to ask)."""
        return self._conn.execute(
            "SELECT count(*) FROM chunks WHERE id NOT IN (SELECT rowid FROM chunks_vec)"
        ).fetchone()[0]

    def embed_missing(self, embedder: Embedder, batch_size: int = 32) -> int:
        """Embed every chunk that has no vector yet; return how many were embedded.

        - Missing = rows of `chunks` whose id is not a rowid in `chunks_vec`, in id order.
        - Texts go to embedder.embed_passages in batches of at most batch_size (bounded
          memory on the Mac). The embedder adds the "passage: " prefix, not this method.
        - Each batch is stored in its own transaction: if batch 3 fails, batches 1-2 stay
          and the next run continues from batch 3.
        - The embedder must return exactly one vector per text: otherwise ValueError, and
          nothing from that batch is stored.
        - Nothing missing: return 0 without calling the embedder.
        Raises ValueError if batch_size < 1.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        missing_rows = self._conn.execute(
            "SELECT id, text FROM chunks WHERE id NOT IN (SELECT rowid FROM chunks_vec) ORDER BY id"
        ).fetchall()
        if not missing_rows:
            return 0
        added = 0
        for i in range(0, len(missing_rows), batch_size):
            batch = missing_rows[i : i + batch_size]
            rowids, texts = zip(*batch, strict=True)
            vectors = embedder.embed_passages(texts)
            if len(vectors) != len(batch):
                raise ValueError(f"embedder returned {len(vectors)} vectors for {len(batch)} texts")
            with self._conn:  # one transaction per batch: a crash keeps finished batches
                for rowid, vector in zip(rowids, vectors, strict=True):
                    self._conn.execute(
                        "INSERT INTO chunks_vec(rowid, embedding) VALUES (?, ?)",
                        (rowid, to_blob(vector)),
                    )
            added += len(batch)
        return added

    def search(self, query_vector: Sequence[float], k: int = 10) -> list[SearchHit]:
        """The k chunks whose vectors are closest to query_vector, best first.

        score = cosine similarity = 1 - distance (higher = better, 1.0 = same direction).
        The hits carry the full Chunk (document, page, text) for the citation.
        Empty index gives []. Raises ValueError if k < 1.
        """
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        query_blob = to_blob(query_vector)
        rows = self._conn.execute(
            "WITH knn AS ("
            "  SELECT rowid, distance FROM chunks_vec WHERE embedding MATCH ? AND k = ?"
            ")"
            " SELECT c.doc_sha256, c.page_number, c.chunk_index, c.text, knn.distance"
            " FROM knn JOIN chunks AS c ON c.id = knn.rowid"
            " ORDER BY knn.distance",
            (query_blob, k),
        ).fetchall()
        return [
            SearchHit(
                chunk=Chunk(
                    doc_sha256=doc_sha256,
                    page_number=page_number,
                    chunk_index=chunk_index,
                    text=text,
                ),
                score=1 - distance,
            )
            for doc_sha256, page_number, chunk_index, text, distance in rows
        ]
