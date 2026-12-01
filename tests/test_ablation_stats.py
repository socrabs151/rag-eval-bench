"""Statistics sections of scripts/run_ablation.py: bootstrap CIs and paired tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_ablation.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("run_ablation", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(label: str, recall: list[float], mrr: list[float]) -> dict:
    mean_recall = sum(recall) / len(recall)
    mean_mrr = sum(mrr) / len(mrr)
    return {
        "label": label,
        "environment": {},
        "retriever": label,
        "reranker": None,
        "run_id": label,
        "dataset": "test",
        "metrics": {
            "recall_at_5": round(mean_recall, 3),
            "mrr_at_5": round(mean_mrr, 3),
            "retrieval_ms": 0,
            "latency_ms": 0,
        },
        "recall_values": recall,
        "mrr_values": mrr,
        "index_s": 0.0,
        "p50_ms": 0,
        "p95_ms": 0,
        "questions": len(recall),
    }


def test_identical_runs_have_zero_difference_and_full_p_value() -> None:
    module = _load_module()
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0]
    statistics = module.compute_statistics([_row("a", values, values), _row("b", values, values)])

    assert len(statistics["pairs"]) == 1
    pair = statistics["pairs"][0]
    assert pair["first"] == "a" and pair["second"] == "b"
    assert pair["recall"]["diff"] == 0.0
    assert pair["recall"]["p_value"] == 1.0
    assert pair["mrr"]["diff"] == 0.0
    assert pair["mrr"]["p_value"] == 1.0


def test_intervals_contain_the_mean_and_are_deterministic() -> None:
    module = _load_module()
    recall_a = [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    mrr_a = [0.5, 0.25, 0.5, 0.25, 0.5, 0.5, 0.25, 0.5]
    recall_b = [1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]
    mrr_b = [0.5, 0.5, 0.25, 0.5, 0.25, 0.5, 0.5, 0.25]
    rows = [_row("a", recall_a, mrr_a), _row("b", recall_b, mrr_b)]

    one = module.compute_statistics(rows)
    two = module.compute_statistics(rows)

    assert one == two
    for entry in one["per_config"].values():
        for metric in ("recall", "mrr"):
            assert entry[metric]["low"] <= entry[metric]["mean"] <= entry[metric]["high"]
    pair = one["pairs"][0]
    assert 0.0 <= pair["recall"]["p_value"] <= 1.0
    assert pair["recall"]["low"] <= pair["recall"]["diff"] <= pair["recall"]["high"]


def test_chunking_configs_have_unique_labels() -> None:
    module = _load_module()

    labels = [module.config_label(config) for config in module.CONFIGS]

    assert len(labels) == len(set(labels))
    assert any("chunks 200/0" in label for label in labels)
    assert any("chunks 800/100" in label for label in labels)
    assert module.config_label({"retriever": "bm25"}) == "BM25"


def test_render_includes_both_statistics_sections() -> None:
    module = _load_module()
    rows = [
        _row("BM25", [1.0, 0.0, 1.0], [0.5, 0.25, 0.5]),
        _row("Dense (bi-encoder)", [1.0, 1.0, 0.0], [0.5, 0.5, 0.25]),
    ]
    statistics = module.compute_statistics(rows)
    markdown = module.render_markdown(
        rows,
        dataset="scifact",
        k=5,
        candidates=20,
        chunk_size=400,
        chunk_overlap=50,
        statistics=statistics,
    )

    assert "## Confidence intervals" in markdown
    assert "## Paired tests" in markdown
    assert "Dense (bi-encoder) − BM25" in markdown
    assert "| BM25 |" in markdown
    assert "| index, s |" in markdown
    assert "nDCG@10 = 0.665" in markdown


def test_render_omits_the_beir_note_for_other_datasets() -> None:
    module = _load_module()
    rows = [_row("BM25", [1.0, 0.0], [0.5, 0.25])]

    markdown = module.render_markdown(
        rows,
        dataset="nfcorpus",
        k=5,
        candidates=20,
        chunk_size=400,
        chunk_overlap=50,
    )

    assert "nDCG@10" not in markdown
