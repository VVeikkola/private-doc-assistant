"""Tests for LlamaServerAnswerer: request shape, response handling, errors.

Most tests replace the HTTP call with a fake (post_json). Two tests run the real urllib
path against a tiny local HTTP server on 127.0.0.1, so no LLM is needed.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from doc_assistant.answerer import LlamaServerAnswerer, LLMError
from doc_assistant.answering import NOT_FOUND, Answer, AnswerFormatError
from doc_assistant.models import Chunk
from doc_assistant.prompts import build_messages

SOURCES = [
    Chunk(doc_sha256="a" * 64, page_number=1, chunk_index=0, text="Irtisanomisaika: ..."),
    Chunk(doc_sha256="b" * 64, page_number=2, chunk_index=3, text="Sopimuskausi ..."),
]


def completion(content, finish_reason="stop"):
    """The part of an OpenAI chat completion response the answerer reads."""
    return {"choices": [{"message": {"role": "assistant", "content": content},
                         "finish_reason": finish_reason}]}  # fmt: skip


class FakeServer:
    """Records each request and returns a fixed response."""

    def __init__(self, response):
        self.response = response
        self.calls = []

    def __call__(self, url, body, timeout):
        self.calls.append((url, body, timeout))
        return self.response


def test_sends_the_prompt_to_the_chat_endpoint():
    server = FakeServer(completion("Yksi kuukausi [1]."))
    answerer = LlamaServerAnswerer("http://mac:8080/", max_tokens=123, post_json=server)

    answerer.answer("Irtisanomisaika?", SOURCES)

    url, body, _ = server.calls[0]
    assert url == "http://mac:8080/v1/chat/completions"
    assert body["messages"] == build_messages("Irtisanomisaika?", SOURCES)
    assert body["max_tokens"] == 123
    assert body["temperature"] == 0


def test_returns_the_parsed_answer_with_resolved_citations():
    answerer = LlamaServerAnswerer(post_json=FakeServer(completion("Päättyy 31.3.2027 [2].")))

    answer = answerer.answer("Milloin sähkösopimus päättyy?", SOURCES)

    assert answer.found
    assert answer.citations[0].doc_sha256 == "b" * 64
    assert answer.citations[0].page_number == 2


def test_not_found_sentence_gives_a_not_found_answer():
    answerer = LlamaServerAnswerer(post_json=FakeServer(completion(NOT_FOUND)))

    assert answerer.answer("Lemmikit?", SOURCES) == Answer(text=NOT_FOUND, found=False)


def test_no_sources_answers_not_found_without_calling_the_model():
    server = FakeServer(completion("ei pitäisi kutsua"))

    answer = LlamaServerAnswerer(post_json=server).answer("Mitä tahansa?", [])

    assert not answer.found
    assert server.calls == []


def test_answer_cut_off_at_max_tokens_is_rejected():
    # Gemma with --reasoning auto: all tokens spent on thinking, content empty.
    answerer = LlamaServerAnswerer(post_json=FakeServer(completion("", "length")))

    with pytest.raises(AnswerFormatError, match="max_tokens"):
        answerer.answer("Irtisanomisaika?", SOURCES)


def test_null_content_is_an_empty_answer():
    answerer = LlamaServerAnswerer(post_json=FakeServer(completion(None)))

    with pytest.raises(AnswerFormatError, match="empty"):
        answerer.answer("Irtisanomisaika?", SOURCES)


def test_citation_outside_the_sources_is_rejected():
    answerer = LlamaServerAnswerer(post_json=FakeServer(completion("Vuokra on 1 045 € [3].")))

    with pytest.raises(AnswerFormatError, match="unknown source"):
        answerer.answer("Vuokra?", SOURCES)


@pytest.mark.parametrize("response", [{}, {"choices": []}, {"choices": [{"text": "x"}]}])
def test_unexpected_response_shape_is_an_llm_error(response):
    answerer = LlamaServerAnswerer(post_json=FakeServer(response))

    with pytest.raises(LLMError, match="unexpected response"):
        answerer.answer("Vuokra?", SOURCES)


# --- the real urllib path, against a local stub server --------------------------------


@pytest.fixture
def stub_server():
    """A local HTTP server that answers every POST with the JSON in stub.reply."""
    received = []

    class Handler(BaseHTTPRequestHandler):
        reply = completion("Yksi kuukausi [1].")

        def do_POST(self):
            length = int(self.headers["Content-Length"])
            received.append((self.path, json.loads(self.rfile.read(length))))
            data = json.dumps(Handler.reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):  # keep test output quiet
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", received
    server.shutdown()
    server.server_close()


def test_real_http_round_trip(stub_server):
    url, received = stub_server

    answer = LlamaServerAnswerer(url).answer("Irtisanomisaika?", SOURCES)

    assert answer.text == "Yksi kuukausi [1]."
    path, body = received[0]
    assert path == "/v1/chat/completions"
    assert body["temperature"] == 0


def test_unreachable_server_is_an_llm_error(stub_server):
    url, _ = stub_server
    closed_port_url = url.rsplit(":", 1)[0] + ":9"  # discard port: nothing listens there

    with pytest.raises(LLMError, match="cannot reach"):
        LlamaServerAnswerer(closed_port_url, timeout=2).answer("Vuokra?", SOURCES)
