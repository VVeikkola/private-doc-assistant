import hashlib
import os
import re

import pytest

from doc_assistant.ingest.hashing import file_sha256

HELLO_SHA256 = "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03"
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


@pytest.fixture
def write(tmp_path):
    def _write(name: str, data: bytes):
        path = tmp_path / name
        path.write_bytes(data)
        return path

    return _write


def test_known_value(write):
    assert file_sha256(write("a.txt", b"hello\n")) == HELLO_SHA256


def test_empty_file(write):
    assert file_sha256(write("empty.pdf", b"")) == EMPTY_SHA256


def test_format_is_64_lowercase_hex(write):
    digest = file_sha256(write("a.bin", b"\x00\xff" * 10))
    assert re.fullmatch(r"[0-9a-f]{64}", digest)


def test_identity_ignores_filename(write):
    data = b"%PDF-1.7 same bytes"
    assert file_sha256(write("lasku.pdf", data)) == file_sha256(write("copy (1).pdf", data))


def test_one_byte_change_changes_hash(write):
    assert file_sha256(write("a.pdf", b"IBAN FI21")) != file_sha256(write("b.pdf", b"IBAN FI22"))


@pytest.mark.parametrize("chunk_size", [1, 7, 4096, 1 << 20])
def test_chunk_size_does_not_change_result(write, chunk_size):
    data = os.urandom(3 * 4096 + 5)  # not a multiple of any chunk size above
    path = write("random.bin", data)
    assert file_sha256(path, chunk_size=chunk_size) == hashlib.sha256(data).hexdigest()


def test_file_larger_than_chunk(write):
    data = os.urandom(3 * (1 << 20) + 123)
    assert file_sha256(write("big.bin", data)) == hashlib.sha256(data).hexdigest()


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        file_sha256(tmp_path / "nope.pdf")


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_invalid_chunk_size_raises(write, chunk_size):
    with pytest.raises(ValueError, match="chunk_size"):
        file_sha256(write("a.txt", b"x"), chunk_size=chunk_size)
