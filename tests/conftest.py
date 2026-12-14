"""Shared fixtures: fake demo documents generated once per test session."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEMO_SCRIPT = ROOT / "scripts" / "make_demo_docs.py"


@pytest.fixture(scope="session")
def demo_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo")
    subprocess.run([sys.executable, str(DEMO_SCRIPT), "--out", str(out)], check=True)
    return out


@pytest.fixture(scope="session")
def manifest(demo_dir):
    return json.loads((demo_dir / "manifest.json").read_text(encoding="utf-8"))
