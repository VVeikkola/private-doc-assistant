"""Command-line entry point: `uv run doc-assistant ingest`.

A thin layer: it parses arguments, opens the store, calls the pipeline and prints what
happened. All the ingestion logic lives in doc_assistant.ingest.pipeline.
"""

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from doc_assistant.ingest.pipeline import ingest_inbox
from doc_assistant.sqlite_store import SqliteDocumentStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="doc-assistant", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="ingest every file in the inbox")
    ingest.add_argument("--inbox", type=Path, default=Path("inbox"))
    ingest.add_argument("--processed", type=Path, default=Path("processed"))
    ingest.add_argument("--failed", type=Path, default=Path("failed"))
    ingest.add_argument("--db", type=Path, default=Path("data/docs.db"))
    return parser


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
    return 1 if counts["failed"] else 0  # non-zero lets a scheduler notice failures


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "ingest":
        return run_ingest(args)
    return 2  # unreachable: argparse rejects unknown commands


if __name__ == "__main__":
    raise SystemExit(main())
