"""Spike: which retrieval dependencies actually run on this CPU? (phase 2.0, D-024)

The production Mac (i5-3210M) has AVX but no AVX2/FMA. Prebuilt wheels compiled for a
newer baseline crash with "Illegal instruction" (SIGILL) instead of a Python error, so
every candidate runs in its own subprocess and isolated uv environment: a crash there
is reported, not fatal, and the project's own environment is never touched.

Checks:
  1. python+sqlite   SQLite version, FTS5, can Python load SQLite extensions?
  2. sqlite-vec      load the extension, 2000 random 384-d vectors, KNN query time
  3. fastembed       multilingual-e5-small on ONNX Runtime: embed + tiny sanity ranking
  4. torch           the same model with sentence-transformers on CPU-only PyTorch

Checks 3-4 download packages and the model (a few hundred MB, cached by uv / Hugging Face).

Usage:
    uv run python scripts/spike_retrieval_deps.py [--skip-torch]
"""

import argparse
import os
import platform
import signal
import subprocess
import textwrap
import time

PYTHON = "3.12"
TIMEOUT_S = 1800  # first run downloads packages and the model on a slow machine

# A tiny Finnish sanity check: the query must rank the notice-period passage first.
QUERY = "Milloin vuokrasopimuksen voi irtisanoa?"
PASSAGES = [
    "Vuokralaisen irtisanomisaika on yksi kuukausi ja vuokranantajan kolme kuukautta.",
    "Sähkön hinta on 8,49 snt/kWh ja perusmaksu 4,90 euroa kuukaudessa.",
    "Kotivakuutus kattaa irtaimiston palo- ja vesivahingot.",
]

SQLITE_CODE = """
import sqlite3, sys
print("python", sys.version.split()[0], "| sqlite", sqlite3.sqlite_version)
conn = sqlite3.connect(":memory:")
conn.execute("CREATE VIRTUAL TABLE t USING fts5(body)")
print("fts5 OK")
print("enable_load_extension available:", hasattr(conn, "enable_load_extension"))
"""

SQLITE_VEC_CODE = """
import random, sqlite3, struct, time
import sqlite_vec
conn = sqlite3.connect(":memory:")
conn.enable_load_extension(True)
sqlite_vec.load(conn)
conn.enable_load_extension(False)
print("sqlite-vec", conn.execute("SELECT vec_version()").fetchone()[0])
conn.execute("CREATE VIRTUAL TABLE v USING vec0(embedding float[384])")
rng = random.Random(0)
vecs = [[rng.uniform(-1, 1) for _ in range(384)] for _ in range(2000)]
pack = lambda v: struct.pack("384f", *v)
with conn:
    conn.executemany("INSERT INTO v(rowid, embedding) VALUES (?, ?)",
                     [(i, pack(v)) for i, v in enumerate(vecs)])
start = time.perf_counter()
for _ in range(20):
    rows = conn.execute(
        "SELECT rowid, distance FROM v WHERE embedding MATCH ? ORDER BY distance LIMIT 5",
        (pack(vecs[42]),)).fetchall()
ms = (time.perf_counter() - start) / 20 * 1000
assert rows[0][0] == 42, rows
print(f"KNN over 2000 x 384-d: {ms:.1f} ms/query, nearest = itself OK")
"""

EMBED_TEMPLATE = """
import time
QUERY = {query!r}
PASSAGES = {passages!r}
{setup}
start = time.perf_counter()
q = embed(["query: " + QUERY])[0]
p = embed(["passage: " + t for t in PASSAGES])
elapsed = time.perf_counter() - start
dot = lambda a, b: float(sum(x * y for x, y in zip(a, b)))
scores = [dot(q, v) for v in p]
print("dim", len(q), f"| {{elapsed / 4 * 1000:.0f}} ms/text (warm model, batch of 3 + 1)")
for s, t in sorted(zip(scores, PASSAGES), reverse=True):
    print(f"  {{s:.3f}}  {{t[:60]}}")
best = max(range(len(scores)), key=scores.__getitem__)
print("ranking", "OK" if best == 0 else "UNEXPECTED")
"""

FASTEMBED_SETUP = """
from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType
import onnxruntime
print("onnxruntime", onnxruntime.__version__)
# e5-small is not in fastembed's built-in list: register its ONNX export by hand.
TextEmbedding.add_custom_model(
    model="intfloat/multilingual-e5-small",
    pooling=PoolingType.MEAN,
    normalization=True,
    sources=ModelSource(hf="intfloat/multilingual-e5-small"),
    dim=384,
    model_file="onnx/model.onnx",
)
t0 = time.perf_counter()
model = TextEmbedding(model_name="intfloat/multilingual-e5-small")
print(f"model load {time.perf_counter() - t0:.1f} s")
embed = lambda texts: [list(v) for v in model.embed(texts)]
embed(["passage: lämmittely"])  # warm-up
"""

TORCH_SETUP = """
import torch
from sentence_transformers import SentenceTransformer
print("torch", torch.__version__, "| threads", torch.get_num_threads())
t0 = time.perf_counter()
model = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")
print(f"model load {time.perf_counter() - t0:.1f} s")
embed = lambda texts: model.encode(texts, normalize_embeddings=True).tolist()
embed(["passage: lämmittely"])  # warm-up
"""


def embed_code(setup: str) -> str:
    return EMBED_TEMPLATE.format(query=QUERY, passages=PASSAGES, setup=setup)


CHECKS = [
    ("python+sqlite", [], SQLITE_CODE),
    ("sqlite-vec", ["--with", "sqlite-vec"], SQLITE_VEC_CODE),
    ("fastembed (ONNX)", ["--with", "fastembed"], embed_code(FASTEMBED_SETUP)),
    (
        "torch (CPU)",
        [
            "--with", "torch",
            "--with", "sentence-transformers",
            "--index", "https://download.pytorch.org/whl/cpu",
            "--index-strategy", "unsafe-best-match",
        ],
        embed_code(TORCH_SETUP),
    ),
]  # fmt: skip


def run_check(name: str, uv_args: list[str], code: str) -> str:
    cmd = ["uv", "run", "--isolated", "--no-project", "--python", PYTHON, *uv_args]
    cmd += ["python", "-c", textwrap.dedent(code)]
    print(f"\n=== {name} ===", flush=True)
    start = time.perf_counter()
    try:
        env = {**os.environ, "UV_PYTHON_PREFERENCE": "only-managed"}  # same Python as the project
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S, env=env)
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {TIMEOUT_S} s")
        return "TIMEOUT"
    print(proc.stdout.rstrip())
    seconds = time.perf_counter() - start
    if proc.returncode == -signal.SIGILL or proc.returncode == 128 + signal.SIGILL:
        status = "ILLEGAL INSTRUCTION (binary needs a newer CPU, e.g. AVX2)"
    elif proc.returncode != 0:
        tail = proc.stderr.strip().splitlines()[-5:]
        print("stderr (last lines):\n  " + "\n  ".join(tail))
        status = f"ERROR (exit {proc.returncode})"
    else:
        status = "OK"
    print(f"-> {status}  ({seconds:.0f} s incl. install)")
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-torch", action="store_true", help="skip the largest download")
    args = parser.parse_args()

    flags = "?"
    try:
        with open("/proc/cpuinfo") as f:
            cpu_flags = next(line for line in f if line.startswith("flags")).split()
        flags = " ".join(f for f in ("avx", "avx2", "fma", "f16c", "avx512f") if f in cpu_flags)
    except (OSError, StopIteration):
        pass
    print(f"machine {platform.node()} | CPU flags of interest: {flags}")

    results = {}
    for name, uv_args, code in CHECKS:
        if args.skip_torch and name.startswith("torch"):
            continue
        results[name] = run_check(name, uv_args, code)

    print("\n## Summary")
    for name, status in results.items():
        print(f"{name:<18} {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
