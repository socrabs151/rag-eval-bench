"""Planted-error test: judge existing answers against the wrong contexts.

    python scripts/perturbation_test.py --run artifacts/runs/<run>.json \
        --judge openai/gpt-4o-mini --n 60 --out reports/perturbation.md
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_eval_bench.chunking import Chunk  # noqa: E402
from rag_eval_bench.evaluation.judge import LLMJudge  # noqa: E402
from rag_eval_bench.evaluation.stats import paired_bootstrap  # noqa: E402
from rag_eval_bench.llm import PolzaClient  # noqa: E402
from rag_eval_bench.retrieval.base import RetrievedChunk  # noqa: E402
from rag_eval_bench.schemas import ExampleRecord, RunRecord  # noqa: E402
from rag_eval_bench.storage import Store  # noqa: E402


def _hits(example: ExampleRecord, texts: dict[str, tuple[str, str]]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=Chunk(
                id=f"{doc_id}#0",
                doc_id=doc_id,
                title=texts[doc_id][0],
                text=texts[doc_id][1],
            ),
            score=0.0,
        )
        for doc_id in example.retrieved_ids
        if doc_id in texts
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--judge", default="openai/gpt-4o-mini")
    parser.add_argument("--data-dir", type=Path, default=Path("datasets/scifact"))
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("reports/perturbation.md"))
    args = parser.parse_args(argv)

    run = RunRecord.model_validate_json(args.run.read_text(encoding="utf-8"))
    scored = [example for example in run.examples if example.faithfulness is not None]
    sample = random.Random(args.seed).sample(scored, min(args.n, len(scored)))
    store = Store(args.data_dir)
    texts = {doc.id: (doc.title, doc.text) for doc in store.corpus}
    judge = LLMJudge(args.judge, PolzaClient.from_env(), task="claim")

    clean: list[float] = []
    corrupted: list[float] = []
    cost = 0.0
    for index, example in enumerate(sample):
        donor = sample[(index + 1) % len(sample)]
        judgment = judge.judge(example.question, example.answer, _hits(donor, texts))
        cost += judgment.cost_rub
        clean.append(round((example.faithfulness or 0.0) * 2))
        corrupted.append(float(judgment.faithfulness))

    test = paired_bootstrap(clean, corrupted, seed=args.seed)
    drop = -test["diff"]
    dropped = sum(1 for a, b in zip(clean, corrupted, strict=False) if b < a)
    report = {
        "run": run.id,
        "judge": args.judge,
        "examples": len(sample),
        "clean_mean": round(sum(clean) / len(clean), 3),
        "corrupted_mean": round(sum(corrupted) / len(corrupted), 3),
        "drop": round(drop, 3),
        "p_value": round(test["p_value"], 4),
        "share_dropped": round(dropped / len(clean), 3),
        "cost_rub": round(cost, 4),
    }
    markdown = (
        f"# Planted-error test: {run.id}\n\n"
        f"Answers are kept, contexts are swapped for another example's contexts.\n\n"
        f"- examples: {report['examples']}\n"
        f"- faithfulness with real contexts: {report['clean_mean']:.2f} (0-2)\n"
        f"- faithfulness with swapped contexts: {report['corrupted_mean']:.2f}\n"
        f"- drop: {report['drop']:.2f}, paired bootstrap p-value: {report['p_value']:.4f}\n"
        f"- share of examples where the score dropped: {report['share_dropped']:.2f}\n"
        f"- cost: {report['cost_rub']:.2f} RUB\n"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(markdown, encoding="utf-8")
    args.out.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
