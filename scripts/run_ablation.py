"""Run a retrieval ablation and write a Markdown table with the results.

The script is intentionally small: it calls the same runner the CLI uses, so a
number in the report can be reproduced from `artifacts/runs/` by hand.

    python scripts/run_ablation.py --data-dir datasets/scifact \
        --out reports/scifact-ablation.md
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_eval_bench.evaluation.metrics import recall_at_k, reciprocal_rank  # noqa: E402
from rag_eval_bench.evaluation.runner import run_experiment  # noqa: E402
from rag_eval_bench.evaluation.stats import format_interval, paired_bootstrap, summarize  # noqa: E402
from rag_eval_bench.storage import Store  # noqa: E402

DEFAULT_CHUNK_SIZE = 400
DEFAULT_CHUNK_OVERLAP = 50

CONFIGS: list[dict[str, str | int]] = [
    {"retriever": "bm25", "chunk_size": 200, "chunk_overlap": 0},
    {"retriever": "bm25", "chunk_size": 400, "chunk_overlap": 50},
    {"retriever": "bm25", "chunk_size": 800, "chunk_overlap": 100},
    {"retriever": "dense"},
    {"retriever": "hybrid"},
    {"retriever": "hybrid", "reranker": "ms-marco-mini"},
]

CONFIG_LABELS = {
    ("bm25", None): "BM25",
    ("dense", None): "Dense (bi-encoder)",
    ("hybrid", None): "Hybrid (RRF)",
    ("hybrid", "ms-marco-mini"): "Hybrid + cross-encoder",
}


def config_label(config: dict[str, str | int]) -> str:
    """Human-readable label; non-default chunking is marked explicitly."""

    retriever = str(config["retriever"])
    reranker = config.get("reranker")
    reranker_name = str(reranker) if reranker else None
    label = CONFIG_LABELS.get((retriever, reranker_name), retriever)
    chunk_size = int(config.get("chunk_size", DEFAULT_CHUNK_SIZE))
    chunk_overlap = int(config.get("chunk_overlap", DEFAULT_CHUNK_OVERLAP))
    if (chunk_size, chunk_overlap) != (DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP):
        label = f"{label} (chunks {chunk_size}/{chunk_overlap})"
    return label


def percentile(values: list[int], share: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(share * (len(ordered) - 1))))
    return ordered[index]


def run_config(
    store: Store,
    *,
    artifacts: Path,
    config: dict[str, str | int],
    k: int,
    candidates: int,
    dataset: str,
    dense_model: str | None = None,
) -> tuple[dict[str, object], list[int]]:
    retriever = str(config["retriever"])
    reranker = config.get("reranker")
    reranker_name = str(reranker) if reranker else None
    label = config_label(config)
    chunk_size = int(config.get("chunk_size", DEFAULT_CHUNK_SIZE))
    chunk_overlap = int(config.get("chunk_overlap", DEFAULT_CHUNK_OVERLAP))
    name = f"ablation-{retriever}-{reranker_name or 'none'}"
    if (chunk_size, chunk_overlap) != (DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP):
        name += f"-ch{chunk_size}x{chunk_overlap}"
    record = run_experiment(
        store=store,
        artifacts_dir=artifacts,
        retriever=retriever,
        k=k,
        reranker=reranker_name,
        candidates=candidates if reranker_name else 0,
        dense_model=dense_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        name=name,
    )
    latencies = [example.latency_ms for example in record.examples]
    index_seconds = next(
        (stage.ended_at - stage.started_at).total_seconds()
        for stage in record.stages
        if stage.name == "index" and stage.ended_at is not None
    )
    gold = {question.id: question.gold_doc_ids for question in store.questions}
    recall_values = [
        round(recall_at_k(example.retrieved_ids, gold.get(example.id, []), k), 3)
        for example in record.examples
    ]
    mrr_values = [
        round(reciprocal_rank(example.retrieved_ids, gold.get(example.id, []), cut=k), 3)
        for example in record.examples
    ]
    row = {
        "label": label,
        "environment": getattr(record, "environment", {}),
        "retriever": retriever,
        "reranker": reranker_name,
        "run_id": record.id,
        "dataset": dataset,
        "metrics": record.metrics,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "recall_values": recall_values,
        "mrr_values": mrr_values,
        "index_s": round(index_seconds, 1),
        "p50_ms": median(latencies),
        "p95_ms": percentile(latencies, 0.95),
        "questions": len(record.examples),
    }
    return row, latencies


def compute_statistics(rows: list[dict[str, object]]) -> dict[str, object]:
    """95% bootstrap intervals per config and paired tests between neighbours.

    The paired comparison ``second - first`` follows ``paired_bootstrap``; the
    fixed seed in ``stats.py`` makes the numbers reproducible.
    """

    per_config: dict[str, object] = {}
    for row in rows:
        recall = summarize(row["recall_values"]) if row["recall_values"] else None
        mrr = summarize(row["mrr_values"]) if row["mrr_values"] else None
        per_config[row["label"]] = {"recall": recall, "mrr": mrr}
    pairs = []
    for index in range(1, len(rows)):
        first, second = rows[index - 1], rows[index]
        if not first["recall_values"] or not second["recall_values"]:
            continue
        pairs.append(
            {
                "first": first["label"],
                "second": second["label"],
                "recall": paired_bootstrap(first["recall_values"], second["recall_values"]),
                "mrr": paired_bootstrap(first["mrr_values"], second["mrr_values"]),
            }
        )
    return {"per_config": per_config, "pairs": pairs}


def render_statistics(statistics: dict[str, object], k: int) -> str:
    per_config = statistics["per_config"]
    lines = [
        "## Confidence intervals (95% bootstrap over per-example values)",
        "",
        f"| Config | Recall@{k} [95% CI] | MRR@{k} [95% CI] |",
        "|---|---:|---:|",
    ]
    for label, entry in per_config.items():
        recall = entry["recall"]
        mrr = entry["mrr"]
        recall_cell = (
            format_interval(recall["mean"], recall["low"], recall["high"]) if recall else "—"
        )
        mrr_cell = format_interval(mrr["mean"], mrr["low"], mrr["high"]) if mrr else "—"
        lines.append(f"| {label} | {recall_cell} | {mrr_cell} |")
    lines.extend(
        [
            "",
            "## Paired tests (difference of means, second minus first)",
            "",
            f"| Comparison | Δ Recall@{k} [95% CI] | p | Δ MRR@{k} [95% CI] | p |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for pair in statistics["pairs"]:
        recall = pair["recall"]
        mrr = pair["mrr"]
        name = f"{pair['second']} − {pair['first']}"
        lines.append(
            f"| {name} | {format_interval(recall['diff'], recall['low'], recall['high'])} "
            f"| {recall['p_value']:.4f} | {format_interval(mrr['diff'], mrr['low'], mrr['high'])} "
            f"| {mrr['p_value']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_markdown(
    rows: list[dict[str, object]],
    *,
    dataset: str,
    k: int,
    candidates: int,
    chunk_size: int,
    chunk_overlap: int,
    statistics: dict[str, object] | None = None,
) -> str:
    header = (
        f"| Retrieval | Recall@{k} | MRR@{k} | index, s | retrieval, ms (mean) | "
        "rerank, ms (mean) | total p50, ms | total p95, ms |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    machine = rows[0].get("environment") if rows else None
    lines = []
    for row in rows:
        metrics = row["metrics"]
        assert isinstance(metrics, dict)
        rerank_ms = metrics.get("rerank_ms", "—")
        recall_key = next(key for key in metrics if key.startswith("recall_at_"))
        mrr_key = next(key for key in metrics if key.startswith("mrr_at_"))
        lines.append(
            "| {label} | {recall:.3f} | {mrr:.3f} | {index:.0f} | {retrieval} | {rerank} | "
            "{p50:.0f} | {p95:.0f} |".format(
                label=row["label"],
                recall=metrics[recall_key],
                mrr=metrics[mrr_key],
                index=row.get("index_s", 0),
                retrieval=metrics["retrieval_ms"],
                rerank=rerank_ms,
                p50=row["p50_ms"],
                p95=row["p95_ms"],
            )
        )
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    machine_line = ""
    if isinstance(machine, dict) and machine:
        details = ", ".join(f"{key}={value}" for key, value in machine.items())
        machine_line = f"- machine: {details}\n"
    reference_line = ""
    if dataset == "scifact":
        reference_line = (
            "\nReference point: BEIR (Thakur et al., 2021) reports SciFact BM25 "
            "nDCG@10 = 0.665 over full abstracts (Lucene BM25). The metric, ranking "
            "granularity and implementation differ from this table — use it as a "
            "sanity anchor for the BM25 row, not as a direct comparison.\n"
        )
    return (
        f"# Retrieval ablation: {dataset}\n\n"
        f"Generated by `scripts/run_ablation.py` on {stamp}.\n\n"
        f"- top k: {k}, reranker candidates: {candidates}\n"
        f"- default chunks: {chunk_size} characters, {chunk_overlap} overlap "
        "(deviations are marked in the config label)\n"
        f"- generator: extractive baseline (its time is included in the totals)\n"
        f"{machine_line}"
        f"- runs are stored in `artifacts/runs/` and named `ablation-*`\n\n"
        f"{header}{chr(10).join(lines)}\n\n"
        f"Recall@{k} and MRR@{k} follow the runner: a hit is a retrieved chunk whose "
        "document is in the relevance judgements.\n"
        f"{reference_line}"
        f"\n{render_statistics(statistics, k) if statistics else ''}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("datasets/scifact"))
    parser.add_argument("--dataset", default="scifact")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--out", type=Path, default=Path("reports/scifact-ablation.md"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--candidates", type=int, default=20)
    parser.add_argument("--dense-model", default=None)
    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--chunk-overlap", type=int, default=50)
    args = parser.parse_args(argv)

    store = Store(args.data_dir, args.artifacts)
    if not store.questions:
        print(f"no questions in {args.data_dir}; run fetch-data first", file=sys.stderr)
        return 2

    rows = []
    for config in CONFIGS:
        print(f"running {config}", flush=True)
        row, _ = run_config(
            store,
            artifacts=args.artifacts,
            config=config,
            k=args.k,
            candidates=args.candidates,
            dataset=args.dataset,
            dense_model=args.dense_model,
        )
        print(f"  {row['label']}: {row['metrics']}", flush=True)
        rows.append(row)

    statistics = compute_statistics(rows)
    markdown = render_markdown(
        rows,
        dataset=args.dataset,
        k=args.k,
        candidates=args.candidates,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        statistics=statistics,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(markdown, encoding="utf-8")
    payload = {"dataset": args.dataset, "k": args.k, "rows": rows, "statistics": statistics}
    args.out.with_suffix(".json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
