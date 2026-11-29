"""Compare two runs with a paired bootstrap and per-run confidence intervals.

    python scripts/compare_runs.py \\
        --run-a artifacts/runs/a.json --run-b artifacts/runs/b.json \\
        --data-dir datasets/scifact --metric recall
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_eval_bench.evaluation.metrics import recall_at_k, reciprocal_rank  # noqa: E402
from rag_eval_bench.evaluation.stats import (  # noqa: E402
    bootstrap_ci,
    format_interval,
    paired_bootstrap,
)
from rag_eval_bench.schemas import RunRecord  # noqa: E402
from rag_eval_bench.storage import Store  # noqa: E402

METRICS = ("recall", "mrr", "f1", "faithfulness", "judge_relevance", "latency_ms")


def per_example(run: RunRecord, store: Store, metric: str) -> dict[str, float]:
    gold = {question.id: question.gold_doc_ids for question in store.questions}
    values: dict[str, float] = {}
    for example in run.examples:
        if metric == "recall":
            value = recall_at_k(example.retrieved_ids, gold.get(example.id, []), run.config.k)
        elif metric == "mrr":
            value = reciprocal_rank(
                example.retrieved_ids, gold.get(example.id, []), cut=run.config.k
            )
        elif metric == "latency_ms":
            value = float(example.latency_ms)
        elif metric == "f1":
            value = example.f1
        elif metric == "faithfulness":
            if example.faithfulness is None:
                continue
            value = example.faithfulness
        elif metric == "judge_relevance":
            if example.relevance is None:
                continue
            value = example.relevance
        else:
            raise ValueError(f"unknown metric: {metric}")
        values[example.id] = float(value)
    return values


def compare(
    first: RunRecord, second: RunRecord, store: Store, metric: str, iterations: int
) -> dict[str, object]:
    a = per_example(first, store, metric)
    b = per_example(second, store, metric)
    shared = sorted(set(a) & set(b))
    if not shared:
        raise SystemExit("the runs share no examples; compare runs over the same questions")
    left = [a[key] for key in shared]
    right = [b[key] for key in shared]
    low_a, high_a = bootstrap_ci(left, iterations=iterations)
    low_b, high_b = bootstrap_ci(right, iterations=iterations)
    test = paired_bootstrap(left, right, iterations=iterations)
    return {
        "metric": metric,
        "n": len(shared),
        "a": {
            "run": first.id,
            "mean": sum(left) / len(left),
            "low": low_a,
            "high": high_a,
        },
        "b": {
            "run": second.id,
            "mean": sum(right) / len(right),
            "low": low_b,
            "high": high_b,
        },
        "diff": test["diff"],
        "diff_low": test["low"],
        "diff_high": test["high"],
        "p_value": test["p_value"],
    }


def render(result: dict[str, object]) -> str:
    a = result["a"]
    b = result["b"]
    assert isinstance(a, dict) and isinstance(b, dict)
    digits = 0 if result["metric"] == "latency_ms" else 3
    return (
        f"# Paired comparison: {result['metric']}\n\n"
        f"- examples: {result['n']}\n"
        f"- A `{a['run']}`: {format_interval(a['mean'], a['low'], a['high'], digits)} (95% CI)\n"
        f"- B `{b['run']}`: {format_interval(b['mean'], b['low'], b['high'], digits)} (95% CI)\n"
        f"- difference B - A: "
        f"{format_interval(result['diff'], result['diff_low'], result['diff_high'], digits)}\n"
        f"- paired bootstrap p-value: {result['p_value']:.4f}\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-a", type=Path, required=True)
    parser.add_argument("--run-b", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("datasets/scifact"))
    parser.add_argument("--metric", default="recall", choices=METRICS)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    store = Store(args.data_dir)
    first = RunRecord.model_validate_json(args.run_a.read_text(encoding="utf-8"))
    second = RunRecord.model_validate_json(args.run_b.read_text(encoding="utf-8"))
    result = compare(first, second, store, args.metric, args.iterations)
    text = render(result)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        args.out.with_suffix(".json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
