"""Command-line entry point: `uv run doc-assistant ingest | index | search | ask | chunks`.

A thin layer: it parses arguments, opens the store and indexes, calls the library and
prints what happened. The logic lives in doc_assistant.ingest.pipeline,
doc_assistant.indexing, doc_assistant.keyword_index, doc_assistant.vector_index and
doc_assistant.answerer.
"""

import argparse
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from doc_assistant.answerer import DEFAULT_LLM_URL, Answerer, LlamaServerAnswerer, LLMError
from doc_assistant.answering import AnswerFormatError
from doc_assistant.chunking import chunk_document
from doc_assistant.embeddings import DEFAULT_CACHE_DIR, E5_DIM, E5Embedder, Embedder
from doc_assistant.hybrid import hybrid_search
from doc_assistant.indexing import embed_new_chunks, index_new_documents
from doc_assistant.ingest.pipeline import ingest_inbox
from doc_assistant.keyword_index import KeywordIndex
from doc_assistant.models import SearchHit
from doc_assistant.prompts import PROMPT_VERSION
from doc_assistant.sqlite_store import SqliteDocumentStore
from doc_assistant.vector_index import VectorIndex

DEFAULT_DB = Path("data/docs.db")
SNIPPET_CHARS = 160


def load_embedder(models_dir: Path) -> Embedder:
    """The one place the CLI loads e5 (tests replace this function with a fake)."""
    return E5Embedder(cache_dir=models_dir)


def load_answerer(llm_url: str) -> Answerer:
    """The one place the CLI creates the answerer (tests replace this function with a fake)."""
    return LlamaServerAnswerer(llm_url)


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
    ingest.add_argument("--models", type=Path, default=DEFAULT_CACHE_DIR)

    index = commands.add_parser("index", help="index stored documents that are not indexed yet")
    index.add_argument("--db", type=Path, default=DEFAULT_DB)
    index.add_argument("--models", type=Path, default=DEFAULT_CACHE_DIR)

    search = commands.add_parser("search", help="search indexed chunks")
    search.add_argument("query", help='free text, e.g. "milloin irtisanomisaika päättyy"')
    search.add_argument("-k", type=positive_int, default=5, help="number of hits (default 5)")
    search.add_argument(
        "--mode",
        choices=["hybrid", "keyword", "vector"],
        default="hybrid",
        help="hybrid = both fused with RRF (default); keyword = exact words, BM25; "
        "vector = meaning, e5 embeddings",
    )
    search.add_argument("--db", type=Path, default=DEFAULT_DB)
    search.add_argument("--models", type=Path, default=DEFAULT_CACHE_DIR)

    ask = commands.add_parser("ask", help="answer a question from the documents, with sources")
    ask.add_argument("query", help='a question, e.g. "kuinka pitkä irtisanomisaika minulla on"')
    ask.add_argument(
        "-k",
        type=positive_int,
        default=3,
        help="chunks given to the model (default 3: recall@3 0.94 on the demo set, and "
        "every chunk adds prefill time)",
    )
    ask.add_argument("--llm-url", default=DEFAULT_LLM_URL, help=f"default {DEFAULT_LLM_URL}")
    ask.add_argument("--db", type=Path, default=DEFAULT_DB)
    ask.add_argument("--models", type=Path, default=DEFAULT_CACHE_DIR)

    chunks = commands.add_parser("chunks", help="show how a stored document is split into chunks")
    chunks.add_argument("document", help="its original file or folder name, or a SHA-256 prefix")
    chunks.add_argument("--grep", help="only chunks that contain this text (case-insensitive)")
    chunks.add_argument("--db", type=Path, default=DEFAULT_DB)
    return parser


def print_index_summary(store: SqliteDocumentStore, db: Path, models: Path) -> None:
    with KeywordIndex(db) as index:
        summary = index_new_documents(store, index)
    print(f"indexed {summary.documents} documents, {summary.chunks} chunks")

    load_seconds = 0.0

    def timed_load() -> Embedder:
        nonlocal load_seconds
        start = time.perf_counter()
        embedder = load_embedder(models)
        load_seconds = time.perf_counter() - start
        return embedder

    start = time.perf_counter()
    with VectorIndex(db, dim=E5_DIM) as vectors:
        embedded = embed_new_chunks(vectors, timed_load)
    if embedded:
        embed_seconds = time.perf_counter() - start - load_seconds
        print(
            f"embedded {embedded} chunks in {embed_seconds:.1f} s"
            f" ({embed_seconds / embedded * 1000:.0f} ms/chunk, model load {load_seconds:.1f} s)"
        )
    else:
        print("embedded 0 chunks")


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
        print_index_summary(store, args.db, args.models)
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
        print_index_summary(store, args.db, args.models)
    return 0


def vector_hits(args: argparse.Namespace) -> list[SearchHit] | None:
    """None when nothing is embedded yet (then the model is not loaded at all)."""
    with VectorIndex(args.db, dim=E5_DIM) as vectors:
        if vectors.count() == 0:
            return None
        query_vector = load_embedder(args.models).embed_query(args.query)
        return vectors.search(query_vector, k=args.k)


def hybrid_hits(args: argparse.Namespace) -> list[SearchHit]:
    with KeywordIndex(args.db) as keywords, VectorIndex(args.db, dim=E5_DIM) as vectors:
        if vectors.count() == 0:
            print(
                "note: no vectors yet, keyword search only (run: doc-assistant index)",
                file=sys.stderr,
            )
        return hybrid_search(
            args.query, keywords, vectors, lambda: load_embedder(args.models), k=args.k
        )


def run_search(args: argparse.Namespace) -> int:
    if not db_exists(args.db):
        return 2
    if args.mode == "vector":
        hits = vector_hits(args)
        if hits is None:
            print("no vectors yet (run: doc-assistant index)")
            return 0
    elif args.mode == "keyword":
        with KeywordIndex(args.db) as index:
            hits = index.search(args.query, k=args.k)
    else:
        hits = hybrid_hits(args)
    if not hits:
        print("no matches")
    with SqliteDocumentStore(args.db) as store:
        for rank, hit in enumerate(hits, start=1):
            record = store.get(hit.chunk.doc_sha256)
            filename = record.original_filename if record else hit.chunk.doc_sha256[:12]
            text = hit.chunk.text
            snippet = text if len(text) <= SNIPPET_CHARS else text[:SNIPPET_CHARS] + "…"
            where = f"p. {hit.chunk.page_number}  chunk {hit.chunk.chunk_index}"
            print(f"{rank}. {hit.score:7.4f}  {filename}  {where}")
            print(f"   {snippet}")
    return 0


def run_ask(args: argparse.Namespace) -> int:
    if not db_exists(args.db):
        return 2
    start = time.perf_counter()
    sources = [hit.chunk for hit in hybrid_hits(args)]
    retrieved = time.perf_counter()
    try:
        answer = load_answerer(args.llm_url).answer(args.query, sources)
    except LLMError as e:
        print(f"{e} (is llama-server running?)", file=sys.stderr)
        return 2
    except AnswerFormatError as e:
        print(f"the model's answer was rejected: {e}", file=sys.stderr)
        return 1
    answered = time.perf_counter()

    print(answer.text)
    if answer.citations:
        print()
        with SqliteDocumentStore(args.db) as store:
            for c in answer.citations:
                record = store.get(c.doc_sha256)
                filename = record.original_filename if record else c.doc_sha256[:12]
                print(f"[{c.source_number}] {filename}  p. {c.page_number}")
    print(
        f"retrieval {retrieved - start:.1f} s, answer {answered - retrieved:.1f} s, "
        f"{len(sources)} chunks, prompt {PROMPT_VERSION}",
        file=sys.stderr,
    )
    return 0


def run_chunks(args: argparse.Namespace) -> int:
    """Print a document's chunks exactly as indexing makes them (same chunk_document call),
    so you can see where the window boundaries fall and which chunk holds a passage."""
    if not db_exists(args.db):
        return 2
    with SqliteDocumentStore(args.db) as store:
        records = [store.get(sha) for sha in store.hashes()]
    records = [r for r in records if r is not None]
    found = [
        r
        for r in records
        if args.document == r.original_filename or r.sha256.startswith(args.document)
    ]
    if len(found) != 1:
        problem = "no document" if not found else "more than one document matches"
        names = ", ".join(sorted(r.original_filename for r in (found or records)))
        print(f"{problem} {args.document!r}; documents: {names}", file=sys.stderr)
        return 1
    needle = args.grep.casefold() if args.grep else None
    for number, chunk in enumerate(chunk_document(found[0])):
        if needle and needle not in chunk.text.casefold():
            continue
        words = len(chunk.text.split())
        print(f"#{number}  p. {chunk.page_number}  chunk {chunk.chunk_index}, {words} words")
        print(f"{chunk.text}\n")
    return 0


COMMANDS = {
    "ingest": run_ingest,
    "index": run_index,
    "search": run_search,
    "ask": run_ask,
    "chunks": run_chunks,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
