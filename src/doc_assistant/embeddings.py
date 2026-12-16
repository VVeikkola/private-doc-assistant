"""Text embeddings with multilingual-e5-small on ONNX Runtime via fastembed (D-025, D-030).

An embedding turns a text into a fixed-length vector (384 numbers here) so that texts with
similar meaning end up close together, even when they share no exact words
("irtisanomisaika" vs "Irtisanomisajan", "lemmikki" vs "kotieläin").

e5 models are trained with two prefixes and expect them at use time too:
  "query: "    for the user's question
  "passage: "  for the stored text being searched
Leaving them out silently lowers search quality; nothing crashes, so tests guard it.
"""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

E5_MODEL = "intfloat/multilingual-e5-small"
E5_DIM = 384
# Longest input the model reads, counted with the prefix and the <s> </s> markers. Longer
# input is cut from the end WITHOUT a warning (model card: "Long texts will be truncated to
# at most 512 tokens"; fastembed's tokenizer truncates right at 512).
E5_MAX_TOKENS = 512
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

# fastembed's default cache is a temp dir that a reboot wipes; on the Mac that would mean
# re-downloading the model (~4 min, phase 2.0 spike). data/ is gitignored.
DEFAULT_CACHE_DIR = Path("data/models")


class Embedder(Protocol):
    """Anything that turns texts into vectors of length `dim`."""

    dim: int

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per stored text, in the same order."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """The vector for a user question."""
        ...


def passage_inputs(texts: Sequence[str]) -> list[str]:
    return [PASSAGE_PREFIX + t for t in texts]


def query_input(text: str) -> str:
    return QUERY_PREFIX + text


def _register_e5() -> None:
    """fastembed does not ship e5-small: register its ONNX export by hand (once)."""
    from fastembed import TextEmbedding
    from fastembed.common.model_description import ModelSource, PoolingType

    known = {m["model"].lower() for m in TextEmbedding.list_supported_models()}
    if E5_MODEL.lower() in known:
        return
    TextEmbedding.add_custom_model(
        model=E5_MODEL,
        pooling=PoolingType.MEAN,  # e5 = average of the token vectors
        normalization=True,  # unit length, so cosine similarity = dot product
        sources=ModelSource(hf=E5_MODEL),
        dim=E5_DIM,
        model_file="onnx/model.onnx",
    )


class E5Embedder:
    """multilingual-e5-small. Loading takes seconds (minutes on the first, downloading run),
    so create one and reuse it."""

    dim = E5_DIM

    def __init__(self, cache_dir: Path | str = DEFAULT_CACHE_DIR, threads: int | None = None):
        from fastembed import TextEmbedding  # imported here: only commands that embed pay for it

        _register_e5()
        self._model = TextEmbedding(model_name=E5_MODEL, cache_dir=str(cache_dir), threads=threads)

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(passage_inputs(texts))]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.embed([query_input(text)]))).tolist()


def load_e5_token_counter(cache_dir: Path | str = DEFAULT_CACHE_DIR) -> Callable[[str], int]:
    """Return count(text): how many tokens e5 sees for this stored text (2.3c, D-031).

    Counts exactly the model input: "passage: " + text, plus <s> and </s>, with the
    tokenizer file of the downloaded model and truncation OFF (a counter that stops at 512
    could never report a chunk that is too long). Needs the model in cache_dir.
    """
    from tokenizers import Tokenizer

    pattern = "models--" + E5_MODEL.replace("/", "--") + "/snapshots/*/tokenizer.json"
    files = sorted(Path(cache_dir).glob(pattern))
    if not files:
        raise FileNotFoundError(f"e5 tokenizer not found under {cache_dir} (run index first)")
    tokenizer = Tokenizer.from_file(str(files[-1]))
    tokenizer.no_truncation()

    def count(text: str) -> int:
        return len(tokenizer.encode(PASSAGE_PREFIX + text).ids)

    return count
