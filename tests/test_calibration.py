from __future__ import annotations

import csv
from pathlib import Path

import pytest

from rag_eval_bench.evaluation.agreement import agreement, cohens_kappa
from rag_eval_bench.evaluation.calibration import (
    FIELDS,
    LabelRow,
    build_rows,
    evaluate_labels,
    read_labels,
    render_markdown,
    write_csv,
    write_xlsx,
)
from rag_eval_bench.evaluation.runner import run_experiment
from rag_eval_bench.storage import Store

ROOT = Path(__file__).resolve().parents[1]


def test_kappa_is_one_for_perfect_agreement() -> None:
    assert cohens_kappa([0, 1, 2, 2], [0, 1, 2, 2]) == pytest.approx(1.0)


def test_kappa_is_low_for_systematic_disagreement() -> None:
    assert cohens_kappa([0, 0, 0, 0], [2, 2, 2, 2]) == pytest.approx(0.0)
    assert cohens_kappa([1, 1, 1, 1], [0, 0, 0, 0]) == pytest.approx(0.0)


def test_kappa_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        cohens_kappa([1, 2], [1])
    with pytest.raises(ValueError):
        cohens_kappa([], [])


def test_agreement_reports_confusion() -> None:
    report = agreement([2, 1, 0, 2], [2, 0, 0, 2])

    assert report.n == 4
    assert report.accuracy == pytest.approx(0.75)
    assert report.confusion[(2, 2)] == 2
    assert report.confusion[(1, 0)] == 1


def test_sample_is_deterministic_and_sorted(tmp_path: Path) -> None:
    store = Store(ROOT / "data")
    record = run_experiment(store=store, artifacts_dir=tmp_path, k=3)

    first = build_rows(record, store, sample=5, seed=7)
    second = build_rows(record, store, sample=5, seed=7)

    assert [row.id for row in first] == [row.id for row in second]
    assert len(first) == 5
    assert all(row.context for row in first)


def test_csv_roundtrip_and_evaluation(tmp_path: Path) -> None:
    store = Store(ROOT / "data")
    record = run_experiment(store=store, artifacts_dir=tmp_path, k=3)
    rows = build_rows(record, store, sample=2, seed=1)

    path = tmp_path / "labels.csv"
    write_csv(path, rows)
    loaded = read_labels(path)

    assert len(loaded) == 2
    assert loaded[0]["human_faithfulness"] == ""

    for row in loaded:
        row["judge_faithfulness"] = "2"
        row["judge_relevance"] = "1"
        row["human_faithfulness"] = "2"
        row["human_relevance"] = "1"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(loaded)

    report = evaluate_labels(read_labels(path))

    assert report["labelled"] == 2
    assert report["faithfulness"]["kappa"] == pytest.approx(1.0)
    assert report["relevance"]["accuracy"] == pytest.approx(1.0)
    assert "Judge calibration" in render_markdown(report, "demo")


def test_evaluation_rejects_out_of_range_labels() -> None:
    rows = [
        {
            "id": "1",
            "judge_faithfulness": "2",
            "human_faithfulness": "5",
            "judge_relevance": "2",
            "human_relevance": "2",
        }
    ]

    with pytest.raises(ValueError):
        evaluate_labels(rows)


def test_blind_csv_omits_judge_columns(tmp_path: Path) -> None:
    rows = [
        LabelRow(
            id="1",
            question="q",
            answer="a",
            context="c",
            judge_faithfulness=2,
            judge_relevance=1,
        )
    ]
    path = tmp_path / "blind.csv"

    write_csv(path, rows, blind=True)

    header = path.read_text(encoding="utf-8-sig").splitlines()[0]
    assert "judge_" not in header
    assert "human_faithfulness" in header


def test_evaluation_falls_back_to_run_scores(tmp_path: Path) -> None:
    rows = [{"id": "1", "human_faithfulness": "2", "human_relevance": "1"}]

    report = evaluate_labels(rows, {"1": (2, 1)})

    assert report["faithfulness"]["kappa"] == pytest.approx(1.0)
    assert report["relevance"]["accuracy"] == pytest.approx(1.0)


def test_xlsx_roundtrip_keeps_blank_human_columns(tmp_path: Path) -> None:
    rows = [
        LabelRow("1", "q", "a", "c", judge_faithfulness=2, judge_relevance=1),
        LabelRow("2", "q2", "a2", "c2", judge_faithfulness=1, judge_relevance=2),
    ]
    path = tmp_path / "labels.xlsx"

    write_xlsx(path, rows)
    loaded = read_labels(path)

    assert [row["id"] for row in loaded] == ["1", "2"]
    assert loaded[0]["human_faithfulness"] == ""
    assert "judge_faithfulness" not in loaded[0]
