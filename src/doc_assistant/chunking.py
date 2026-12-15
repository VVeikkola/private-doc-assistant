"""Split document pages into overlapping word windows (planning/decisions.md D-026).

Chunks never cross a page boundary, so every chunk cites exactly one page.
"""

from doc_assistant.models import Chunk, DocumentRecord

# Finnish is token-hungry: roughly 2-3 e5 tokens per word. 150 words stays well under the
# model's 512-token limit; verified with the real tokenizer in step 2.3.
DEFAULT_SIZE = 150
DEFAULT_OVERLAP = 30


def split_words(text: str, size: int = DEFAULT_SIZE, overlap: int = DEFAULT_OVERLAP) -> list[str]:
    """Split ``text`` into windows of at most ``size`` words.

    Each window starts ``size - overlap`` words after the previous one, so consecutive
    windows share ``overlap`` words. The last window may be shorter. Words are joined with
    single spaces. Text with no words gives [].

    Raises ValueError unless 1 <= size and 0 <= overlap < size.
    """
    if not (size >= 1 and 0 <= overlap < size):
        raise ValueError("need 1 <= size and 0 <= overlap < size")
    words = text.split()
    chunks = []
    start = 0
    step = size - overlap
    while start < len(words):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
        start += step
    return chunks


def chunk_document(
    record: DocumentRecord, size: int = DEFAULT_SIZE, overlap: int = DEFAULT_OVERLAP
) -> list[Chunk]:
    """All chunks of a document, page by page, in reading order."""
    chunks = []
    for page in record.pages:
        for index, text in enumerate(split_words(page.text, size, overlap)):
            chunks.append(
                Chunk(
                    doc_sha256=record.sha256,
                    page_number=page.page_number,
                    chunk_index=index,
                    text=text,
                )
            )
    return chunks
