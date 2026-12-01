from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer

from .base import Retriever
from ..chunking import Chunk
from ..schemas import SearchResult


DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


def _prefixes(model_name: str) -> tuple[str, str]:
    """Model-specific encode prefixes: (query_prefix, passage_prefix).

    Embedding families are trained with different input formats; encoding
    raw text with the wrong format silently degrades retrieval quality.
    """
    name = model_name.lower()
    if "e5" in name:
        return "query: ", "passage: "
    if "bge" in name:
        return "Represent this sentence for searching relevant passages: ", ""
    return "", ""


@dataclass
class _ModelCache:
    model: SentenceTransformer
    corpus_hash: str
    vectors: np.ndarray | None


_MODELS: dict[str, SentenceTransformer] = {}
_VECTORS: dict[str, np.ndarray] = {}


def _corpus_fingerprint(chunks: list[Chunk]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk.id.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(chunk.text.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


class DenseRetriever(Retriever):
    """Bi-encoder dense retrieval with an in-memory corpus cache."""

    def __init__(self, chunks: list[Chunk], model_name: str = DEFAULT_MODEL) -> None:
        self.chunks = chunks
        self.model_name = model_name
        self._query_prefix, self._passage_prefix = _prefixes(model_name)
        self._corpus_hash = _corpus_fingerprint(chunks)
        self._vectors: np.ndarray | None = None

    def _load_model(self) -> SentenceTransformer:
        if self.model_name not in _MODELS:
            _MODELS[self.model_name] = SentenceTransformer(self.model_name)
        return _MODELS[self.model_name]

    def _encode_corpus(self) -> np.ndarray:
        key = f"{self.model_name}:{self._corpus_hash}"
        if key not in _VECTORS:
            model = self._load_model()
            texts = [f"{self._passage_prefix}{chunk.text}" for chunk in self.chunks]
            _VECTORS[key] = model.encode(texts, normalize_embeddings=True)
        return _VECTORS[key]

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        model = self._load_model()
        vectors = self._encode_corpus()
        query_vector = model.encode(
            [f"{self._query_prefix}{query}"], normalize_embeddings=True
        )[0]
        scores = vectors @ query_vector
        top = np.argsort(-scores)[:k]
        results: list[SearchResult] = []
        for idx in top:
            chunk = self.chunks[int(idx)]
            results.append(SearchResult(doc_id=chunk.doc_id, score=float(scores[idx])))
        return results
