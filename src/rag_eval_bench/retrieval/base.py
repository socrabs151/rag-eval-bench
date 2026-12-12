from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ..chunking import Chunk


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float


def dedup_by_doc(hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Keep the best-ranked chunk of each document, preserving order.

    Chunk-level rankers (BM25, RRF, cross-encoders) can fill the top of the
    ranking with sibling chunks of one document; downstream stages that
    consume whole documents should see each document once.
    """

    seen: set[str] = set()
    unique: list[RetrievedChunk] = []
    for hit in hits:
        if hit.chunk.doc_id in seen:
            continue
        seen.add(hit.chunk.doc_id)
        unique.append(hit)
    return unique


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        """Return the top-k chunks for a query, best first."""
        ...
