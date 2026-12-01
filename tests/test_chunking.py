import pytest

from rag_eval_bench.chunking import SENTENCE_BOUNDARY, chunk_documents
from rag_eval_bench.schemas import CorpusDoc

# lengths: 11, 12, 13, 10
SENTENCES = [
    "Alpha beta.",
    "Gamma delta.",
    "Epsilon zeta.",
    "Eta theta.",
]


def _doc(text: str) -> CorpusDoc:
    return CorpusDoc(id="doc", title="Doc", text=text)


def test_sentence_mode_keeps_a_short_document_whole() -> None:
    chunks = chunk_documents([_doc("One sentence here. Second one follows.")])
    assert len(chunks) == 1
    assert chunks[0].text == "One sentence here. Second one follows."


def test_sentence_mode_packs_whole_sentences_up_to_the_size() -> None:
    text = " ".join(SENTENCES)  # 4 sentences, 11 characters each
    chunks = chunk_documents([_doc(text)], size=24, overlap=0)
    assert [chunk.text for chunk in chunks] == [
        "Alpha beta. Gamma delta.",
        "Epsilon zeta. Eta theta.",
    ]


def test_sentence_mode_overlap_carries_whole_trailing_sentences() -> None:
    text = " ".join(SENTENCES)
    chunks = chunk_documents([_doc(text)], size=24, overlap=12)
    assert [chunk.text for chunk in chunks] == [
        "Alpha beta. Gamma delta.",
        "Gamma delta.",
        "Epsilon zeta. Eta theta.",
    ]


def test_sentence_mode_never_cuts_inside_a_sentence() -> None:
    text = " ".join(SENTENCES)
    chunks = chunk_documents([_doc(text)], size=24, overlap=12)
    pieces = [piece for chunk in chunks for piece in SENTENCE_BOUNDARY.split(chunk.text)]
    deduped = [
        piece for index, piece in enumerate(pieces) if index == 0 or piece != pieces[index - 1]
    ]
    assert deduped == SENTENCES
    assert chunks[0].text.startswith(SENTENCES[0])
    assert chunks[-1].text.endswith(SENTENCES[-1])


def test_sentence_mode_hard_splits_a_sentence_larger_than_the_size() -> None:
    oversized = "x" * 250
    chunks = chunk_documents([_doc(f"{oversized}. End.")], size=100, overlap=0)
    assert len(chunks) == 3
    assert chunks[0].text == "x" * 100
    assert chunks[1].text == "x" * 100
    assert chunks[2].text == "x" * 50 + ". End."


def test_sentence_mode_makes_progress_when_one_sentence_fills_a_chunk() -> None:
    text = " ".join(SENTENCES)
    chunks = chunk_documents([_doc(text)], size=13, overlap=11)
    assert [chunk.text for chunk in chunks] == SENTENCES


def test_sentence_mode_rejects_an_unknown_mode() -> None:
    with pytest.raises(ValueError, match="unknown chunking mode"):
        chunk_documents([_doc("text")], mode="paragraphs")


def test_character_mode_splits_with_exact_character_overlap() -> None:
    text = "abcdefghij" * 200
    chunks = chunk_documents([_doc(text)], size=400, overlap=50, mode="chars")
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 400 for chunk in chunks)
    assert chunks[0].id == "doc#0"
    assert chunks[1].id == "doc#1"
    assert chunks[0].text[-50:] in chunks[1].text


def test_character_mode_keeps_a_short_document_whole() -> None:
    chunks = chunk_documents([_doc("short text")], mode="chars")
    assert len(chunks) == 1
    assert chunks[0].text == "short text"


def test_chunking_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        chunk_documents([], size=100, overlap=100)
