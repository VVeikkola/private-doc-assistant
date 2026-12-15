"""Measure ingestion speed on the demo documents (run this on the production Mac).

Each repeat starts from scratch in a temporary folder: a copy of the demo PDFs in an
inbox, an empty SQLite store. Nothing is written to the real inbox/, processed/ or data/.
Prints the environment, a per-document table (median over repeats), sanity checks and a
ready-made row for planning/metrics.md.

Usage:
    uv run python scripts/make_demo_docs.py          # once, if data/demo is missing
    uv run python scripts/bench_ingest.py [--repeats 3] [--demo data/demo]
"""

import argparse
import json
import platform
import resource
import shutil
import statistics
import subprocess
import tempfile
import time
from datetime import date
from pathlib import Path

from doc_assistant.ingest.pipeline import ingest_file
from doc_assistant.sqlite_store import SqliteDocumentStore


def cmd_output(args: list[str]) -> str:
    try:
        out = subprocess.run(args, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return "?"
    return out.stdout.strip().splitlines()[0] if out.stdout.strip() else "?"


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "?"


def run_once(demo: Path, pdfs: list[Path]) -> dict:
    """Ingest every demo PDF into a fresh store, then once more as duplicates."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        inbox, processed, failed = tmp / "inbox", tmp / "processed", tmp / "failed"
        inbox.mkdir()
        docs = {}
        with SqliteDocumentStore(tmp / "docs.db") as store:
            for pdf in pdfs:
                path = Path(shutil.copy(pdf, inbox / pdf.name))
                start = time.perf_counter()
                result = ingest_file(path, store, processed, failed)
                seconds = time.perf_counter() - start
                record = store.get(result.sha256)
                docs[pdf.name] = {
                    "status": result.status,
                    "reason": result.reason,
                    "seconds": seconds,
                    "pages": len(record.pages) if record else 0,
                    "ocr_pages": sum(p.method == "ocr" for p in record.pages) if record else 0,
                    "text": "\n".join(p.text for p in record.pages) if record else "",
                }

            duplicate_seconds = []
            for pdf in pdfs:
                path = Path(shutil.copy(pdf, inbox / f"copy-{pdf.name}"))
                start = time.perf_counter()
                result = ingest_file(path, store, processed, failed)
                duplicate_seconds.append(time.perf_counter() - start)
                assert result.status == "duplicate", result
    return {"docs": docs, "duplicate_seconds": duplicate_seconds}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demo", type=Path, default=Path("data/demo"))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    pdfs = sorted(args.demo.glob("*.pdf"))
    if not pdfs:
        print(f"no PDFs in {args.demo}: run scripts/make_demo_docs.py first")
        return 2
    manifest = json.loads((args.demo / "manifest.json").read_text(encoding="utf-8"))

    commit = cmd_output(["git", "rev-parse", "--short", "HEAD"])
    print("## Environment")
    print(f"date        {date.today().isoformat()}")
    print(f"commit      {commit}")
    print(f"machine     {platform.node()}  {cpu_model()}")
    print(f"os          {cmd_output(['lsb_release', '-ds'])}  kernel {platform.release()}")
    print(f"python      {platform.python_version()}")
    print(f"tesseract   {cmd_output(['tesseract', '--version'])}")
    print(f"repeats     {args.repeats}  (run 1 includes cold caches)\n")

    runs = []
    for i in range(args.repeats):
        start = time.perf_counter()
        runs.append(run_once(args.demo, pdfs))
        print(f"run {i + 1}/{args.repeats}: {time.perf_counter() - start:.1f} s")

    print("\n## Per document (median over runs)")
    print(f"{'document':<42} {'status':<9} {'pages':>5} {'ocr':>4} {'s':>7} {'s/page':>7}")
    text_per_page, ocr_per_page = [], []
    for pdf in pdfs:
        first = runs[0]["docs"][pdf.name]
        seconds = statistics.median(r["docs"][pdf.name]["seconds"] for r in runs)
        pages = first["pages"] or 1
        per_page = seconds / pages
        (ocr_per_page if first["ocr_pages"] else text_per_page).append(per_page)
        print(
            f"{pdf.name:<42} {first['status']:<9} {first['pages']:>5} {first['ocr_pages']:>4} "
            f"{seconds:>7.3f} {per_page:>7.3f}"
        )
        if first["reason"]:
            print(f"    reason: {first['reason']}")

    duplicate_ms = statistics.median(s for r in runs for s in r["duplicate_seconds"]) * 1000
    usage_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    usage_children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024

    print("\n## Checks")
    statuses = {d["status"] for r in runs for d in r["docs"].values()}
    print(f"all ingested          {'OK' if statuses == {'ingested'} else 'FAIL ' + str(statuses)}")
    for doc in manifest["documents"]:
        if doc.get("scanned"):
            iban = doc["planted_pii"]["iban"].replace(" ", "")
            text = runs[0]["docs"][doc["filename"]]["text"].replace(" ", "")
            print(f"scan IBAN found (OCR) {'OK' if iban in text else 'FAIL'}  ({doc['filename']})")
    print(f"duplicate cost        {duplicate_ms:.1f} ms median (hash + lookup + delete)")
    print(
        f"peak RSS              python {usage_self:.0f} MB, largest child {usage_children:.0f} MB"
    )

    total_pages = sum(d["pages"] for d in runs[0]["docs"].values())
    text_med = statistics.median(text_per_page) if text_per_page else float("nan")
    ocr_med = statistics.median(ocr_per_page) if ocr_per_page else float("nan")
    print("\n## Row for planning/metrics.md (Ingestion table)")
    print(
        f"| {date.today().isoformat()} | {commit} | {len(pdfs)} | {total_pages} | "
        f"{text_med:.3f} | {ocr_med:.1f} | median of {args.repeats} runs; duplicate "
        f"{duplicate_ms:.1f} ms; peak RSS py {usage_self:.0f} MB / child "
        f"{usage_children:.0f} MB; demo data, fin, 300 dpi |"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
