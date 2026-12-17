"""Versioned prompts for the local answering model (phase 3, D-036).

A prompt is code: a change can make answers better or worse, so it gets a version and a
test, and the answer test set (3.4) is re-run when it changes. PROMPT_VERSION goes into
every log line and metrics row that depends on the prompt.

v1 is the prompt used in the first Mac check on 2026-12-17 (/tmp/llm_check.py): both
Gemma 4 E4B and Qwen3.5-4B followed the citation format and the "not found" sentence, and
both misread the tenant's notice period. It is the baseline the next versions are compared
against.
"""

from collections.abc import Sequence

from doc_assistant.answering import NOT_FOUND
from doc_assistant.models import Chunk

PROMPT_VERSION = "answer-v1"

SYSTEM_PROMPT = (
    "Vastaa suomeksi vain annettujen lähteiden perusteella. Merkitse jokaisen väitteen perään "
    f"lähde muodossa [1]. Jos lähteissä ei ole vastausta, sano: {NOT_FOUND}"
)


def format_sources(sources: Sequence[Chunk]) -> str:
    """Number the sources from 1, the way the model must cite them: "[1] sivu 2:" + text.

    [n] is sources[n - 1], the same rule parse_answer applies to the answer.
    """
    return "\n\n".join(
        f"[{n}] sivu {chunk.page_number}:\n{chunk.text}" for n, chunk in enumerate(sources, 1)
    )


def build_messages(question: str, sources: Sequence[Chunk]) -> list[dict[str, str]]:
    """Chat messages in the OpenAI format: one system message, one user message."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Lähteet:\n{format_sources(sources)}\n\nKysymys: {question}",
        },
    ]
