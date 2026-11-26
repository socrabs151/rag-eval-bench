from __future__ import annotations

from pathlib import Path

import pytest

from rag_eval_bench.evaluation.runner import run_experiment
from rag_eval_bench.evaluation.stats import bootstrap_ci, paired_bootstrap, summarize
from rag_eval_bench.storage import Store

ROOT = Path(__file__).resolve().parents[1]


def test_bootstrap_interval_brackets_the_mean() -> None:
    values = [0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]

    low, high = bootstrap_ci(values, iterations=500, seed=1)

    assert low <= sum(values) / len(values) <= high
    assert 0.0 <= low <= high <= 1.0


def test_bootstrap_is_deterministic_for_a_seed() -> None:
    values = [0.1, 0.9, 0.4, 0.6]

    assert bootstrap_ci(values, iterations=200, seed=3) == bootstrap_ci(
        values, iterations=200, seed=3
    )


def test_paired_bootstrap_reports_no_difference_for_identical_samples() -> None:
    values = [0.0, 1.0, 1.0, 0.0]

    result = paired_bootstrap(values, values, iterations=300, seed=5)

    assert result["diff"] == pytest.approx(0.0)
    assert result["p_value"] == pytest.approx(1.0, abs=0.05)
    assert result["low"] <= 0.0 <= result["high"]


def test_paired_bootstrap_detects_a_clear_difference() -> None:
    first = [0.0] * 50
    second = [1.0] * 50

    result = paired_bootstrap(first, second, iterations=300, seed=5)

    assert result["diff"] == pytest.approx(1.0)
    assert result["p_value"] < 0.01
    assert result["low"] > 0.0


def test_paired_bootstrap_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [1.0, 0.0])


def test_summarize_returns_bounds_and_size() -> None:
    summary = summarize([0.2, 0.4, 0.6], iterations=200, seed=2)

    assert summary["n"] == 3.0
    assert summary["low"] <= summary["mean"] <= summary["high"]


def test_per_example_metrics_align_with_runs(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "compare_runs", ROOT / "scripts" / "compare_runs.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    store = Store(ROOT / "data")
    record = run_experiment(store=store, artifacts_dir=tmp_path, k=3)

    recall = module.per_example(record, store, "recall_at_5")
    mrr = module.per_example(record, store, "mrr_at_10")

    assert len(recall) == len(record.examples)
    assert all(value in (0.0, 1.0) for value in recall.values())
    assert all(0.0 <= value <= 1.0 for value in mrr.values())
