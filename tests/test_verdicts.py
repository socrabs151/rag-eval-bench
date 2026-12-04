from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest

from rag_eval_bench import datasets
from rag_eval_bench.datasets import convert_scifact
from rag_eval_bench.evaluation.verdicts import (
    accuracy,
    class_f1,
    confusion,
    macro_f1,
    normalize_label,
    parse_verdict,
)
from rag_eval_bench.storage import Store

FIXTURE = Path(__file__).parent / "fixtures" / "scifact_mini"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Verdict: SUPPORT\nBecause [1].", "SUPPORT"),
        ("verdict - contradict", "CONTRADICT"),
        ("Verdict: NOT ENOUGH INFORMATION\nNo data.", "NOINFO"),
        ("The claim is refuted by [2].", "CONTRADICT"),
        ("The context does not support the claim.", "NOINFO"),
        ("There is no evidence for this.", "NOINFO"),
        ("The claim is supported by [1].", "SUPPORT"),
        ("", None),
        ("Unrelated text.", None),
    ],
)
def test_parse_verdict(text: str, expected: str | None) -> None:
    assert parse_verdict(text) == expected


def test_normalize_label() -> None:
    assert normalize_label("SUPPORT") == "SUPPORT"
    assert normalize_label("REFUTE") == "CONTRADICT"
    assert normalize_label("") == "NOINFO"


def _write_claims_archive(source: Path) -> None:
    payload = "\n".join(
        [
            json.dumps(
                {
                    "id": 1,
                    "claim": "What does retrieval-augmented generation combine?",
                    "evidence": {"101": [{"label": "SUPPORT"}]},
                }
            ),
            json.dumps({"id": 2, "claim": "How does BM25 rank documents?", "evidence": {}}),
        ]
    )
    buffer = io.BytesIO(payload.encode("utf-8"))
    with tarfile.open(source / "_source" / "data.tar.gz", "w:gz") as tar:
        info = tarfile.TarInfo("data/claims_dev.jsonl")
        info.size = len(buffer.getvalue())
        tar.addfile(info, buffer)


def test_conversion_attaches_gold_labels(tmp_path: Path) -> None:
    source = tmp_path / "source"
    (source / "_source").mkdir(parents=True)
    for relative in ("corpus.jsonl", "queries.jsonl"):
        (source / "_source" / relative).write_bytes((FIXTURE / "_source" / relative).read_bytes())
    (source / "_source" / "qrels").mkdir(parents=True)
    (source / "_source" / "qrels" / "test.tsv").write_bytes(
        (FIXTURE / "_source" / "qrels" / "test.tsv").read_bytes()
    )
    _write_claims_archive(source)

    _, _, _ = convert_scifact(source, tmp_path / "out", datasets.SPECS["scifact"])

    store = Store(tmp_path / "out")
    labels = {item.id: item.reference_label for item in store.questions}
    assert labels["1"] == "SUPPORT"
    assert labels["2"] == "NOINFO"


def test_confusion_and_accuracy() -> None:
    pairs = [("SUPPORT", "SUPPORT"), ("SUPPORT", "NOINFO"), ("CONTRADICT", "CONTRADICT")]

    table = confusion(pairs)

    assert table["SUPPORT"]["SUPPORT"] == 1
    assert table["SUPPORT"]["NOINFO"] == 1
    assert accuracy(pairs) == pytest.approx(2 / 3)


def test_macro_f1_averages_per_class_scores() -> None:
    pairs = [
        ("SUPPORT", "SUPPORT"),
        ("SUPPORT", "SUPPORT"),
        ("CONTRADICT", "CONTRADICT"),
        ("NOINFO", "SUPPORT"),
    ]

    scores = class_f1(pairs)

    assert scores["SUPPORT"] == pytest.approx(0.8)
    assert scores["CONTRADICT"] == pytest.approx(1.0)
    assert scores["NOINFO"] == 0.0
    assert macro_f1(pairs) == pytest.approx(0.6)
