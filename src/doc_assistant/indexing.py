"""Bring the search index up to date with the document store (D-028).

The index is derived data. Instead of indexing inside the ingest step, this catch-up step
indexes every stored document the index does not have yet. That one rule also covers a
crash between storing and indexing, and a database ingested before the index existed.
"""

from dataclasses import dataclass

from doc_assistant.chunking import chunk_document
from doc_assistant.keyword_index import KeywordIndex
from doc_assistant.storage import DocumentStore


@dataclass(frozen=True)
class IndexSummary:
    documents: int  # documents indexed in this run
    chunks: int  # chunks added in this run


def index_new_documents(store: DocumentStore, index: KeywordIndex) -> IndexSummary:
    """Chunk and index every stored document that has no chunks in the index yet.

    Safe to run any number of times: documents already indexed are skipped. A document
    with no text at all (e.g. OCR found nothing) gives no chunks and is checked again on
    the next run, which costs only a chunking pass.
    """
    documents = chunks = 0
    for sha256 in store.hashes():
        if index.contains_document(sha256):
            continue
        record = store.get(sha256)
        if record is None:  # listed a moment ago; only possible with concurrent writers
            continue
        added = index.add(chunk_document(record))
        if added:
            documents += 1
            chunks += added
    return IndexSummary(documents=documents, chunks=chunks)
