"""Tests for the e5 embedder: prefixes always, the real model only when it is downloaded.

The real-model tests need data/models/ (fill it once with `uv run doc-assistant index`
or by creating an E5Embedder); otherwise they are skipped, so CI never downloads 470 MB.
"""

import math

import pytest

from doc_assistant.embeddings import (
    DEFAULT_CACHE_DIR,
    E5_DIM,
    E5_MAX_TOKENS,
    E5Embedder,
    load_e5_token_counter,
    passage_inputs,
    query_input,
)


def test_passages_get_the_passage_prefix():
    assert passage_inputs(["Vuokra on 850 €.", "Lasku"]) == [
        "passage: Vuokra on 850 €.",
        "passage: Lasku",
    ]


def test_query_gets_the_query_prefix():
    assert query_input("Milloin voin irtisanoa?") == "query: Milloin voin irtisanoa?"


model_downloaded = pytest.mark.skipif(
    not any(DEFAULT_CACHE_DIR.glob("*multilingual-e5-small*")),
    reason="e5 model not downloaded to data/models/",
)


@pytest.fixture(scope="module")
def e5():
    return E5Embedder()


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))  # vectors are unit length


@model_downloaded
def test_real_vectors_have_384_dims_and_unit_length(e5):
    vectors = e5.embed_passages(["Vuokra on 850 euroa.", "Lasku erääntyy."])

    assert [len(v) for v in vectors] == [E5_DIM, E5_DIM]
    assert all(math.isclose(math.hypot(*v), 1.0, abs_tol=1e-4) for v in vectors)


@model_downloaded
def test_inflected_form_is_found_by_meaning(e5):
    # The case keyword search missed on the first real document (2026-12-16), in fake text.
    passages = [
        "Irtisanomisajan pituus on yksi kuukausi vuokralaisen osalta.",
        "Sähkön hinta on 8,49 snt/kWh ja perusmaksu 4,90 euroa.",
        "Kotivakuutus kattaa irtaimiston palo- ja vesivahingot.",
    ]
    q = e5.embed_query("irtisanomisaika")
    scores = [cosine(q, p) for p in e5.embed_passages(passages)]

    assert scores.index(max(scores)) == 0


@model_downloaded
def test_synonym_is_found_by_meaning(e5):
    passages = [
        "Kotieläimiä saa pitää huoneistossa vuokranantajan luvalla.",
        "Vuokra maksetaan kuukauden ensimmäisenä päivänä.",
        "Saunavuorot sovitaan isännöitsijän kanssa.",
    ]
    q = e5.embed_query("Saako asunnossa olla lemmikkejä?")
    scores = [cosine(q, p) for p in e5.embed_passages(passages)]

    assert scores.index(max(scores)) == 0


@pytest.fixture(scope="module")
def count_tokens():
    return load_e5_token_counter()


@model_downloaded
def test_counter_includes_prefix_and_special_tokens(count_tokens):
    # <s> "▁passage" ":" "▁" </s> = 5 tokens even for an empty text (the trailing space of
    # the prefix is a token of its own when nothing follows)
    assert count_tokens("") == 5
    assert count_tokens("Irtisanomisajan pituus on yksi kuukausi.") == 15


@model_downloaded
def test_counter_does_not_truncate(count_tokens):
    assert count_tokens("sana " * 1000) > E5_MAX_TOKENS
