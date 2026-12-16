"""Data quality checks over derived data (D-031).

A check measures a whole dataset against an assumption and reports numbers, never text,
so it can run on the Mac over real documents and be pasted back safely.

First check (2.3c): does every chunk fit in the embedding model's input? D-026 assumed
"150 words is about 300-450 tokens < 512". If a chunk is longer, the model silently reads
only its first 512 tokens: the end of the chunk is never searchable by meaning.
"""

import statistics
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from doc_assistant.embeddings import E5_MAX_TOKENS
from doc_assistant.models import Chunk


@dataclass(frozen=True)
class TokenReport:
    chunks: int  # how many chunks were checked
    median_tokens: float  # middle value: half of the chunks are shorter
    max_tokens: int  # the longest chunk
    tokens_per_word: float  # all tokens / all words (D-026 assumed 2-3 for Finnish)
    over_limit: tuple[str, ...]  # chunk_ids with more than `limit` tokens, in input order


def token_report(
    chunks: Iterable[Chunk],
    count_tokens: Callable[[str], int],
    limit: int = E5_MAX_TOKENS,
) -> TokenReport:
    """Measure every chunk's token count against the model's input limit.

    - count_tokens(chunk.text) gives the tokens the model sees for that chunk (the counter
      already includes the "passage: " prefix and the special tokens). It is slow on big
      datasets: call it exactly once per chunk.
    - chunks may be a one-shot iterator (e.g. rows streamed from SQLite): go through it
      only once.
    - Words are whitespace-separated (str.split()), as in the chunker (D-026).
    - A chunk with exactly `limit` tokens fits; only more than `limit` is over.
    Raises ValueError if there are no chunks (a report of nothing hides a broken query).
    """
    token_counts = []
    word_counts = []
    over_limit = []
    for c in chunks:
        tokens = count_tokens(c.text)
        words = len(c.text.split())
        token_counts.append(tokens)
        word_counts.append(words)
        if tokens > limit:
            over_limit.append(c.chunk_id)

    if not token_counts:
        raise ValueError("no chunks to report")

    median_tokens = statistics.median(token_counts)
    total_tokens = sum(token_counts)
    total_words = sum(word_counts)
    tokens_per_word = total_tokens / total_words if total_words else 0.0

    return TokenReport(
        chunks=len(token_counts),
        median_tokens=median_tokens,
        max_tokens=max(token_counts),
        tokens_per_word=tokens_per_word,
        over_limit=tuple(over_limit),
    )
