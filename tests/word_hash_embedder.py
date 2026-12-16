"""A fast, deterministic stand-in for e5 in CLI and indexing tests (no model download).

Bag of words hashed into E5_DIM buckets and normalised: texts that share words get
similar vectors. Good enough to check wiring; says nothing about real search quality.
"""

import math
import re
import zlib

from doc_assistant.embeddings import E5_DIM


class WordHashEmbedder:
    dim = E5_DIM

    def __init__(self) -> None:
        self.passages_embedded = 0

    def _vector(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for word in re.findall(r"\w+", text.lower()):
            v[zlib.crc32(word.encode()) % self.dim] += 1.0
        norm = math.hypot(*v) or 1.0
        return [x / norm for x in v]

    def embed_passages(self, texts):
        self.passages_embedded += len(texts)
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)
