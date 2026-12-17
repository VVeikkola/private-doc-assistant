"""Tests for the versioned answer prompt: numbering must match what parse_answer expects."""

from doc_assistant.answering import NOT_FOUND
from doc_assistant.models import Chunk
from doc_assistant.prompts import PROMPT_VERSION, SYSTEM_PROMPT, build_messages, format_sources

SOURCES = [
    Chunk(doc_sha256="a" * 64, page_number=1, chunk_index=0, text="Vuokra: 1 045,00 €."),
    Chunk(doc_sha256="b" * 64, page_number=2, chunk_index=3, text="Eräpäivä: 28.12.2026."),
]


def test_sources_are_numbered_from_one_with_their_page():
    text = format_sources(SOURCES)

    assert text == "[1] sivu 1:\nVuokra: 1 045,00 €.\n\n[2] sivu 2:\nEräpäivä: 28.12.2026."


def test_system_prompt_names_the_exact_not_found_sentence():
    # parse_answer recognises NOT_FOUND; the prompt must ask for that same sentence.
    assert NOT_FOUND in SYSTEM_PROMPT


def test_messages_are_one_system_and_one_user_message():
    messages = build_messages("Mikä on eräpäivä?", SOURCES)

    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert messages[1]["content"].startswith("Lähteet:\n[1] sivu 1:")
    assert messages[1]["content"].endswith("\n\nKysymys: Mikä on eräpäivä?")


def test_prompt_has_a_version():
    assert PROMPT_VERSION == "answer-v1"
