from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .schemas import CorpusDoc

SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    text: str


def _character_pieces(text: str, size: int, overlap: int) -> list[str]:
    step = size - overlap
    pieces: list[str] = []
    start = 0
    while True:
        end = min(start + size, len(text))
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            return pieces
        start += step


def _split_sentences(text: str) -> list[str]:
    return [piece.strip() for piece in SENTENCE_BOUNDARY.split(text) if piece.strip()]


def _fit_groups(sentences: list[str], size: int, overlap: int) -> list[list[str]]:
    """Group consecutive sentences into chunks of at most ``size`` characters.

    A new group re-carries trailing sentences of the previous one, up to
    ``overlap`` characters, so the overlap stays approximate but never starts
    or ends a chunk mid-sentence.
    """

    groups: list[list[str]] = []
    start = 0
    count = len(sentences)
    while start < count:
        group: list[str] = []
        length = 0
        cursor = start
        while cursor < count:
            extra = len(sentences[cursor]) + (1 if group else 0)
            if group and length + extra > size:
                break
            group.append(sentences[cursor])
            length += extra
            cursor += 1
        groups.append(group)
        if cursor >= count:
            break
        carry: list[str] = []
        carry_length = 0
        for sentence in reversed(group):
            extra = len(sentence) + (1 if carry else 0)
            if carry_length + extra > overlap:
                break
            carry.insert(0, sentence)
            carry_length += extra
        next_start = cursor - len(carry)
        start = next_start if next_start > start else start + 1
    return groups


def _sentence_pieces(text: str, size: int, overlap: int) -> list[str]:
    sentences: list[str] = []
    for sentence in _split_sentences(text):
        if len(sentence) <= size:
            sentences.append(sentence)
        else:
            # A sentence alone larger than the budget is hard-split; the
            # boundary is mid-sentence, which is unavoidable in that case.
            sentences.extend(
                sentence[offset : offset + size] for offset in range(0, len(sentence), size)
            )
    return [" ".join(group) for group in _fit_groups(sentences, size, overlap)]


def chunk_documents(
    docs: Sequence[CorpusDoc],
    *,
    size: int = 400,
    overlap: int = 50,
    mode: str = "sentences",
) -> list[Chunk]:
    """Split documents into chunks.

    ``mode="sentences"`` (default) packs whole sentences up to ``size``
    characters and re-carries up to ``overlap`` characters of trailing
    sentences into the next chunk, so chunk edges never cut a sentence.
    ``mode="chars"`` keeps the original fixed character windows with exact
    character overlap (useful for reproducing earlier numbers).
    """

    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be non-negative and smaller than size")
    if mode not in ("sentences", "chars"):
        raise ValueError(f"unknown chunking mode: {mode}")
    chunks: list[Chunk] = []
    for doc in docs:
        text = " ".join(doc.text.split())
        if not text:
            continue
        if mode == "chars":
            pieces = _character_pieces(text, size, overlap)
        else:
            pieces = _sentence_pieces(text, size, overlap)
        for index, piece in enumerate(pieces):
            chunks.append(
                Chunk(
                    id=f"{doc.id}#{index}",
                    doc_id=doc.id,
                    title=doc.title,
                    text=piece,
                )
            )
    return chunks
