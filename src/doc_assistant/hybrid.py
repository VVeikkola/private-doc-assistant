"""Hybrid search: fuse keyword (BM25) and vector rankings with Reciprocal Rank Fusion (D-032).

The two searches fail differently: keyword search misses inflected forms and synonyms,
vector search is weak on exact codes and its scores are close together. RRF combines
them by RANK only, so BM25 scores (0..20-ish) and cosine scores (0.7..1.0) never have to be
put on the same scale:

    RRFscore(d) = sum over rankings r of 1 / (k + r(d)),   ranks start at 1, k = 60

Cormack, Clarke & Büttcher, "Reciprocal Rank Fusion outperforms Condorcet and individual
Rank Learning Methods", SIGIR 2009.
"""

from collections.abc import Callable, Sequence

from doc_assistant.embeddings import Embedder
from doc_assistant.keyword_index import KeywordIndex
from doc_assistant.models import Chunk, SearchHit
from doc_assistant.vector_index import VectorIndex

RRF_K = 60  # the paper's value: "fixed during a pilot investigation and not altered"
# How many hits each search contributes before fusion. A chunk just outside a list misses
# at most 1/(60 + 21) ≈ 0.012 from it; whether deeper lists help is measured in 2.5.
HYBRID_DEPTH = 20


def rrf_fuse(
    rankings: Sequence[Sequence[SearchHit]], k: int = RRF_K, limit: int = 10
) -> list[SearchHit]:
    """Fuse ranked hit lists into one, best first.

    - Each list is ordered best first; the first hit has rank 1.
    - A chunk is identified by chunk.chunk_id. Its fused score is the sum of 1 / (k + rank)
      over the lists it appears in; a list it is missing from adds nothing.
    - The input scores are ignored: only positions matter.
    - Returned hits carry the chunk and the fused score; at most `limit` of them.
    - Equal fused scores keep the order in which the chunks were first seen, going through
      the lists in the order given (list 1 first, then list 2, ...).
    - No lists, or only empty lists, gives [].
    Raises ValueError if limit < 1.
    """
    if limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")
    fused: dict[str, tuple[Chunk, float]] = {}  # chunk_id -> (chunk, fused score)
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            chunk_id = hit.chunk.chunk_id
            chunk, score = fused.get(chunk_id, (hit.chunk, 0.0))
            fused[chunk_id] = (chunk, score + 1 / (k + rank))
    fused_hits = [SearchHit(chunk=c, score=s) for c, s in fused.values()]
    fused_hits.sort(key=lambda h: -h.score)  # best first
    return fused_hits[:limit]


def hybrid_search(
    query: str,
    keywords: KeywordIndex,
    vectors: VectorIndex,
    load_embedder: Callable[[], Embedder],
    k: int = 10,
    depth: int = HYBRID_DEPTH,
) -> list[SearchHit]:
    """Keyword and vector search, fused with RRF; the k best hits (D-032).

    The keyword list goes first, so on a tie an exact word match wins. If nothing is
    embedded yet, only keyword search runs and the model is not loaded.
    Note: vector search always has nearest neighbours, so with vectors present this never
    returns [] for a non-empty index, however unrelated the query.
    """
    depth = max(depth, k)  # each list must be able to supply k hits on its own
    rankings = [keywords.search(query, k=depth)]
    if vectors.count() > 0:
        query_vector = load_embedder().embed_query(query)
        rankings.append(vectors.search(query_vector, k=depth))
    return rrf_fuse(rankings, limit=k)
