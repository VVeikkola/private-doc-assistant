"""Command-line entry point: `uv run doc-assistant ingest | index | search`.

A thin layer: it parses arguments, opens the store and index, calls the library and
prints what happened. The logic lives in doc_assistant.ingest.pipeline,
doc_assistant.indexing and doc_assistant.keyword_index.
"""

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from doc_assistant.indexing import index_new_documents
from doc_assistant.ingest.pipeline import ingest_inbox
from doc_assistant.keyword_index import KeywordIndex
from doc_assistant.sqlite_store import SqliteDocumentStore

DEFAULT_DB = Path("data/docs.db")
SNIPPET_CHARS = 160


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="doc-assistant", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="ingest every file in the inbox")
    ingest.add_argument("--inbox", type=Path, default=Path("inbox"))
    ingest.add_argument("--processed", type=Path, default=Path("processed"))
    ingest.add_argument("--failed", type=Path, default=Path("failed"))
    ingest.add_argument("--db", type=Path, default=DEFAULT_DB)

    index = commands.add_parser("index", help="index stored documents that are not indexed yet")
    index.add_argument("--db", type=Path, default=DEFAULT_DB)

    search = commands.add_parser("search", help="keyword search (BM25) over indexed chunks")
    search.add_argument("query", help='free text, e.g. "milloin irtisanomisaika päättyy"')
    search.add_argument("-k", type=positive_int, default=5, help="number of hits (default 5)")
    search.add_argument("--db", type=Path, default=DEFAULT_DB)
    return parser


def print_index_summary(store: SqliteDocumentStore, db: Path) -> None:
    with KeywordIndex(db) as index:
        summary = index_new_documents(store, index)
    print(f"indexed {summary.documents} documents, {summary.chunks} chunks")


def run_ingest(args: argparse.Namespace) -> int:
    if not args.inbox.is_dir():
        print(f"inbox folder not found: {args.inbox}", file=sys.stderr)
        return 2
    args.db.parent.mkdir(parents=True, exist_ok=True)

    with SqliteDocumentStore(args.db) as store:
        results = ingest_inbox(args.inbox, store, args.processed, args.failed)
        for r in results:
            line = f"{r.status:<9}  {r.sha256[:12]}  {r.filename}"
            print(f"{line}  ({r.reason})" if r.reason else line)
        counts = Counter(r.status for r in results)
        print(
            f"{len(results)} files: {counts['ingested']} ingested, "
            f"{counts['duplicate']} duplicate, {counts['failed']} failed"
        )
        print_index_summary(store, args.db)
    return 1 if counts["failed"] else 0  # non-zero lets a scheduler notice failures


def db_exists(db: Path) -> bool:
    """index and search never create a database: a typo in --db should not look empty."""
    if db.is_file():
        return True
    print(f"database not found: {db} (run ingest first)", file=sys.stderr)
    return False


def run_index(args: argparse.Namespace) -> int:
    if not db_exists(args.db):
        return 2
    with SqliteDocumentStore(args.db) as store:
        print_index_summary(store, args.db)
    return 0


def run_search(args: argparse.Namespace) -> int:
    if not db_exists(args.db):
        return 2
    with KeywordIndex(args.db) as index, SqliteDocumentStore(args.db) as store:
        hits = index.search(args.query, k=args.k)
        if not hits:
            print("no matches")
        for rank, hit in enumerate(hits, start=1):
            record = store.get(hit.chunk.doc_sha256)
            filename = record.original_filename if record else hit.chunk.doc_sha256[:12]
            text = hit.chunk.text
            snippet = text if len(text) <= SNIPPET_CHARS else text[:SNIPPET_CHARS] + "…"
            print(f"{rank}. {hit.score:6.2f}  {filename}  p. {hit.chunk.page_number}")
            print(f"   {snippet}")
    return 0


COMMANDS = {"ingest": run_ingest, "index": run_index, "search": run_search}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
