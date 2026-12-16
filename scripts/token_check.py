"""Data quality check 2.3c: does every indexed chunk fit in e5's 512-token input? (D-031)

Prints numbers only (counts, token statistics, page/chunk positions), never chunk text,
so the output from the Mac's real documents is safe to paste.

Exit code 0 = every chunk fits, 1 = some chunk is over the limit (usable as a gate later).

Usage:
    uv run python scripts/token_check.py [--db data/docs.db] [--models data/models]
"""

import argparse
import sqlite3
import sys
from collections.abc import Iterator
from pathlib import Path

from doc_assistant.embeddings import DEFAULT_CACHE_DIR, E5_MAX_TOKENS, load_e5_token_counter
from doc_assistant.models import Chunk
from doc_assistant.quality import token_report


def stream_chunks(db: Path) -> Iterator[Chunk]:
    """Rows one at a time: the report must cope with a one-shot iterator."""
    conn = sqlite3.connect(db)
    try:
        yield from (
            Chunk(doc_sha256=sha, page_number=page, chunk_index=index, text=text)
            for sha, page, index, text in conn.execute(
                "SELECT doc_sha256, page_number, chunk_index, text FROM chunks ORDER BY id"
            )
        )
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=Path("data/docs.db"))
    parser.add_argument("--models", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()
    if not args.db.is_file():
        print(f"database not found: {args.db}", file=sys.stderr)
        return 2

    report = token_report(stream_chunks(args.db), load_e5_token_counter(args.models))

    print(f"chunks           {report.chunks}")
    print(f"median tokens    {report.median_tokens:g}")
    print(f"max tokens       {report.max_tokens}  (limit {E5_MAX_TOKENS})")
    print(f"tokens per word  {report.tokens_per_word:.2f}  (D-026 assumed 2-3)")
    print(f"over limit       {len(report.over_limit)}")
    for chunk_id in report.over_limit:
        sha, page, index = chunk_id.split(":")
        print(f"  doc {sha[:8]}  p. {page}  chunk {index}")
    return 1 if report.over_limit else 0


if __name__ == "__main__":
    raise SystemExit(main())
