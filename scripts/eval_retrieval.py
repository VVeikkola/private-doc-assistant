"""Retrieval evaluation on the demo documents: recall@k, MRR and latency per search mode (2.5).

Builds a throw-away corpus from scripts/make_demo_docs.py (real OCR, real e5), runs every
query of eval/demo_queries.jsonl through keyword, vector and hybrid search, and prints:
  1. recall@1/3/5 and MRR per mode, with p50/p95 search latency (model already loaded)
  2. recall@1 per query kind and mode
  3. each query's first relevant rank per mode ("-" = not in the top k)
All data is fake, so the whole output is safe to paste from the Mac. Latency is only a
result when measured on the Mac (CLAUDE.md).

Usage:
    uv run python scripts/eval_retrieval.py [--queries eval/demo_queries.jsonl]
        [--models data/models] [-k 10] [--repeat 3]
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from doc_assistant.embeddings import DEFAULT_CACHE_DIR, E5_DIM, E5Embedder
from doc_assistant.evaluation import (
    first_relevant_rank,
    load_queries,
    mean_reciprocal_rank,
    recall_at_k,
)
from doc_assistant.hybrid import hybrid_search
from doc_assistant.indexing import embed_new_chunks, index_new_documents
from doc_assistant.ingest.pipeline import ingest_inbox
from doc_assistant.keyword_index import KeywordIndex
from doc_assistant.sqlite_store import SqliteDocumentStore
from doc_assistant.vector_index import VectorIndex

ROOT = Path(__file__).resolve().parents[1]
MODES = ["keyword", "vector", "hybrid"]
KINDS = ["exact", "paraphrase", "inflection", "synonym"]


def build_corpus(work: Path, models: Path) -> tuple[Path, E5Embedder, float]:
    """Demo docs → inbox → ingest → keyword index → vectors. Returns db, model, build seconds."""
    demo, inbox = work / "demo", work / "inbox"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make_demo_docs.py"), "--out", str(demo)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    inbox.mkdir()
    for pdf in demo.glob("*.pdf"):
        shutil.copy(pdf, inbox / pdf.name)
    for folder in (demo / "photos").iterdir():
        shutil.copytree(folder, inbox / folder.name)

    db = work / "docs.db"
    start = time.perf_counter()
    with SqliteDocumentStore(db) as store:
        results = ingest_inbox(inbox, store, work / "processed", work / "failed")
        failed = [r.filename for r in results if r.status != "ingested"]
        if failed:
            raise SystemExit(f"demo ingest failed for {failed}")
        with KeywordIndex(db) as keywords:
            index_new_documents(store, keywords)
    embedder = E5Embedder(cache_dir=models)
    with VectorIndex(db, dim=E5_DIM) as vectors:
        embed_new_chunks(vectors, lambda: embedder)
    return db, embedder, time.perf_counter() - start


def percentile(values: list[float], p: int) -> float:
    """Nearest-rank percentile: the smallest value with at least p % of values at or below."""
    ordered = sorted(values)
    return ordered[max(0, -(-p * len(ordered) // 100) - 1)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--queries", type=Path, default=ROOT / "eval" / "demo_queries.jsonl")
    parser.add_argument("--models", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("-k", type=int, default=10, help="hits per search (default 10)")
    parser.add_argument("--repeat", type=int, default=3, help="timing runs per query")
    args = parser.parse_args()

    queries = load_queries(args.queries)
    answerable = [q for q in queries if q.kind != "off_topic"]

    with tempfile.TemporaryDirectory() as tmp:
        db, embedder, build_s = build_corpus(Path(tmp), args.models)
        ranks: dict[str, dict[str, int | None]] = {m: {} for m in MODES}
        times: dict[str, list[float]] = {m: [] for m in MODES}
        with KeywordIndex(db) as keywords, VectorIndex(db, dim=E5_DIM) as vectors:
            chunks = vectors.count()
            search = {
                "keyword": lambda q: keywords.search(q, k=args.k),
                "vector": lambda q: vectors.search(embedder.embed_query(q), k=args.k),
                "hybrid": lambda q: hybrid_search(q, keywords, vectors, lambda: embedder, k=args.k),
            }
            for mode in MODES:
                for q in answerable:
                    for _ in range(args.repeat):
                        start = time.perf_counter()
                        hits = search[mode](q.question)
                        times[mode].append((time.perf_counter() - start) * 1000)
                    ranks[mode][q.id] = first_relevant_rank(hits, q)

    off_topic = len(queries) - len(answerable)
    print(f"corpus: {chunks} chunks, built in {build_s:.1f} s | queries: {len(answerable)} "
          f"answerable + {off_topic} off_topic (not scored) | k = {args.k}\n")  # fmt: skip

    print(f"{'mode':<8} {'R@1':>5} {'R@3':>5} {'R@5':>5} {'MRR':>5}   {'p50 ms':>7} {'p95 ms':>7}")
    for mode in MODES:
        r = list(ranks[mode].values())
        print(
            f"{mode:<8} {recall_at_k(r, 1):5.2f} {recall_at_k(r, 3):5.2f} "
            f"{recall_at_k(r, 5):5.2f} {mean_reciprocal_rank(r):5.2f}   "
            f"{percentile(times[mode], 50):7.1f} {percentile(times[mode], 95):7.1f}"
        )

    print(f"\nrecall@1 by kind  {''.join(f'{m:>9}' for m in MODES)}")
    for kind in KINDS:
        ids = [q.id for q in answerable if q.kind == kind]
        if ids:
            cells = "".join(f"{recall_at_k([ranks[m][i] for i in ids], 1):9.2f}" for m in MODES)
            print(f"  {kind:<11} n={len(ids):<2}{cells}")

    print(f"\nfirst relevant rank per query  {''.join(f'{m:>8}' for m in MODES)}")
    for q in answerable:
        cells = "".join(f"{ranks[m][q.id] or '-':>8}" for m in MODES)
        print(f"  {q.id} {q.kind:<11} {q.question[:24]:<24}{cells}")
    print("\nNote: with this few queries one query moves recall by "
          f"{1 / len(answerable):.2f}; compare modes, do not over-read small gaps.")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
