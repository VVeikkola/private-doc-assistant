"""Answering: question + retrieved chunks -> validated Answer (phase 3, D-004, D-036).

Answerer is the one interface the rest of the system uses. v1 is LlamaServerAnswerer: the
local llama.cpp server through its OpenAI-compatible /v1/chat/completions endpoint. v2
(phase 8) puts the outbound gate and the Claude API behind the same interface.

The HTTP call uses only the standard library (urllib): one POST, no extra dependency on the
Mac. Tests replace it through the post_json argument.
"""

import json
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from doc_assistant.answering import NOT_FOUND, Answer, AnswerFormatError, parse_answer
from doc_assistant.models import Chunk
from doc_assistant.prompts import build_messages

DEFAULT_LLM_URL = "http://127.0.0.1:8080"
DEFAULT_MAX_TOKENS = 300  # a cited answer is ~60-100 tokens (Mac, 2026-12-17)
DEFAULT_TIMEOUT_S = 900.0  # prefill alone can take minutes on the Mac (metrics.md, phase 3)

PostJson = Callable[[str, dict[str, Any], float], dict[str, Any]]


class LLMError(RuntimeError):
    """The LLM server could not be reached or returned something that is not a completion."""


class Answerer(Protocol):
    def answer(self, question: str, sources: Sequence[Chunk]) -> Answer: ...


def urllib_post_json(url: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    """POST a JSON body and return the decoded JSON response."""
    request = urllib.request.Request(
        url, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        raise LLMError(f"LLM server returned HTTP {e.code} for {url}") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise LLMError(f"cannot reach the LLM server at {url}: {e}") from e
    except json.JSONDecodeError as e:
        raise LLMError(f"LLM server at {url} did not return JSON") from e


class LlamaServerAnswerer:
    """Answers with a llama.cpp server (or any OpenAI-compatible chat endpoint)."""

    def __init__(
        self,
        base_url: str = DEFAULT_LLM_URL,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        timeout: float = DEFAULT_TIMEOUT_S,
        post_json: PostJson = urllib_post_json,
    ) -> None:
        self._url = base_url.rstrip("/") + "/v1/chat/completions"
        self._max_tokens = max_tokens
        self._timeout = timeout
        self._post_json = post_json

    def answer(self, question: str, sources: Sequence[Chunk]) -> Answer:
        if not sources:  # nothing to read: no need to spend minutes on the Mac
            return Answer(text=NOT_FOUND, found=False)
        body = {
            "messages": build_messages(question, sources),
            "max_tokens": self._max_tokens,
            "temperature": 0,  # same question + sources -> same answer (comparable runs)
        }
        response = self._post_json(self._url, body, self._timeout)
        try:
            choice = response["choices"][0]
            content = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"unexpected response shape from {self._url}") from e
        if choice.get("finish_reason") == "length":
            # Cut off mid-answer, or all tokens spent on thinking (Gemma with
            # --reasoning auto returned empty content this way on 2026-12-17).
            raise AnswerFormatError(f"answer cut off at max_tokens={self._max_tokens}")
        return parse_answer(content, sources)
