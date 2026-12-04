from __future__ import annotations

import hashlib
from collections.abc import Sequence

from ..chunking import Chunk
from .base import RetrievedChunk

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

_MODELS: dict[str, object] = {}
_VECTORS: dict[tuple[str, str], object] = {}


def _prefixes(model_name: str) -> tuple[str, str]:
    """(query prefix, passage prefix) for known model families.

    E5 models are trained with ``query:`` / ``passage:`` prefixes, BGE v1.x models
    take the retrieval instruction on the query side only; anything else is encoded
    raw.
    """

    name = model_name.lower()
    if "e5" in name:
        return "query: ", "passage: "
    if "bge" in name:
        return "Represent this sentence for searching relevant passages: ", ""
    return "", ""


class DenseRetriever:
    """Bi-encoder retriever backed by sentence-transformers, imported lazily."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        model_name: str = DEFAULT_MODEL,
        batch_size: int = 32,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                "Dense retrieval needs the optional dependency: pip install -e '.[retrieval]'"
            ) from error
        self._chunks = list(chunks)
        self._query_prefix, self._passage_prefix = _prefixes(model_name)
        self._model = _MODELS.get(model_name)
        if self._model is None:
            self._model = SentenceTransformer(model_name)
            _MODELS[model_name] = self._model
        key = (model_name, _corpus_key(self._chunks))
        cached = _VECTORS.get(key)
        if cached is None:
            cached = self._model.encode(
                [f"{self._passage_prefix}{chunk.text}" for chunk in self._chunks],
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            _VECTORS[key] = cached
        self._vectors = cached

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        vector = self._model.encode([f"{self._query_prefix}{query}"], normalize_embeddings=True)[0]
        scores = self._vectors @ vector
        order = scores.argsort()[::-1][:k]
        return [
            RetrievedChunk(chunk=self._chunks[index], score=float(scores[index])) for index in order
        ]


def _corpus_key(chunks: list[Chunk]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk.id.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(chunk.text.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()
