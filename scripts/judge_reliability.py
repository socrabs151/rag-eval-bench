"""Reliability audit of the checklist judge: no human labels required.

    python scripts/judge_reliability.py --run artifacts/runs/<run>.json \\
        --out reports/judge-reliability.md
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_eval_bench.chunking import Chunk  # noqa: E402
from rag_eval_bench.evaluation.agreement import agreement  # noqa: E402
from rag_eval_bench.evaluation.judge_checklist import ChecklistJudge  # noqa: E402
from rag_eval_bench.llm import PolzaClient  # noqa: E402
from rag_eval_bench.retrieval.base import RetrievedChunk  # noqa: E402
from rag_eval_bench.schemas import ExampleRecord, RunRecord  # noqa: E402
from rag_eval_bench.storage import Store  # noqa: E402

DETECTION_MARGIN = 0.2


def hits_for(
    example: ExampleRecord, donor: ExampleRecord, texts: dict[str, tuple[str, str]]
) -> list[RetrievedChunk]:
    """Contexts of ``donor``, presented as if they were retrieved for ``example``."""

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
        for doc_id in donor.retrieved_ids
        if doc_id in texts
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("datasets/scifact"))
    parser.add_argument("--judge", default="openai/gpt-4o-mini")
    parser.add_argument("--second", default="deepseek/deepseek-v3.2")
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--out", type=Path, default=Path("reports/judge-reliability.md"))
    parser.add_argument(
        "--only-empty",
        action="store_true",
        help="run only the empty-context planted check",
    )
    args = parser.parse_args(argv)

    run = RunRecord.model_validate_json(args.run.read_text(encoding="utf-8"))
    store = Store(args.data_dir)
    texts = {doc.id: (doc.title, doc.text) for doc in store.corpus}
    sample = random.Random(1).sample(run.examples, min(args.n, len(run.examples)))
    client = PolzaClient.from_env()
    cost = 0.0

    primary = ChecklistJudge(args.judge, client, temperature=0.0)
    clean: dict[str, float] = {}
    rejected = 0
    statements_total = 0
    for example in sample:
        judgment = primary.judge(
            example.question, example.answer, hits_for(example, example, texts)
        )
        clean[example.id] = judgment.share
        rejected += judgment.invalid_quotes
        statements_total += len(judgment.statements)
        cost += judgment.cost_rub

    if args.only_empty:
        empty: dict[str, float] = {}
        for example in sample:
            judgment = primary.judge(example.question, example.answer, [])
            empty[example.id] = judgment.share if judgment.share is not None else 0.0
            cost += judgment.cost_rub
        informative = [e for e in sample if e.verdict in ("SUPPORT", "CONTRADICT")] or sample
        drops = [empty[e.id] < clean[e.id] - DETECTION_MARGIN for e in informative]
        report = {
            "run": run.id,
            "judge": args.judge,
            "examples": len(informative),
            "clean_mean": round(statistics.mean(clean[e.id] for e in informative), 3),
            "empty_mean": round(statistics.mean(empty[e.id] for e in informative), 3),
            "detection_recall": round(sum(drops) / len(drops), 3),
            "cost_rub": round(cost, 2),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            "# Empty-context planted check\n\n"
            f"- judge: {args.judge}\n"
            f"- informative examples: {report['examples']}\n"
            f"- supported share with real contexts: {report['clean_mean']}\n"
            f"- supported share with no context: {report['empty_mean']}\n"
            f"- detection recall (drop > {DETECTION_MARGIN}): {report['detection_recall']}\n"
            f"- cost: {report['cost_rub']} RUB\n",
            encoding="utf-8",
        )
        args.out.with_suffix(".json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(args.out.read_text(encoding="utf-8"))
        return 0

    sample = [e for e in sample if clean.get(e.id) is not None]
    if not sample:
        raise SystemExit("no examples with a definite share")
    # 1. self-consistency at non-zero temperature
    noisy = ChecklistJudge(args.judge, client, temperature=args.temperature)
    passes: list[dict[str, float]] = []
    for _ in range(args.repeats):
        row = {}
        for example in sample:
            judgment = noisy.judge(
                example.question, example.answer, hits_for(example, example, texts)
            )
            row[example.id] = judgment.share if judgment.share is not None else 0.0
            cost += judgment.cost_rub
        passes.append(row)
    spread = [statistics.pstdev([row[example.id] for row in passes]) for example in sample]
    stable = sum(1 for value in spread if value <= 0.1) / len(spread)
    binary = [[1 if row[example.id] >= 1.0 else 0 for example in sample] for row in passes]
    consistency_kappa = 0.0
    if len(binary) >= 2:
        consistency_kappa = agreement(binary[0], binary[1]).kappa

    # 2. second model on the same answers
    second = ChecklistJudge(args.second, client, temperature=0.0, max_tokens=1200)
    second_shares: dict[str, float] = {}
    for example in sample:
        judgment = second.judge(example.question, example.answer, hits_for(example, example, texts))
        second_shares[example.id] = judgment.share if judgment.share is not None else 0.0
        cost += judgment.cost_rub
    first_binary = [1 if clean[example.id] >= 1.0 else 0 for example in sample]
    second_binary = [1 if second_shares[example.id] >= 1.0 else 0 for example in sample]
    inter = agreement(first_binary, second_binary)
    mean_gap = statistics.mean(
        abs(clean[example.id] - second_shares[example.id]) for example in sample
    )

    # 3. planted errors: informative answers only, another example's contexts
    planted_sample = [e for e in sample if e.verdict in ("SUPPORT", "CONTRADICT")] or sample
    corrupted: dict[str, float] = {}
    for index, example in enumerate(planted_sample):
        donor = planted_sample[(index + 1) % len(planted_sample)]
        judgment = primary.judge(example.question, example.answer, hits_for(example, donor, texts))
        corrupted[example.id] = judgment.share if judgment.share is not None else 0.0
        cost += judgment.cost_rub
    detected = [
        corrupted[example.id] < clean[example.id] - DETECTION_MARGIN for example in planted_sample
    ]
    report = {
        "run": run.id,
        "judge": args.judge,
        "second_judge": args.second,
        "examples": len(sample),
        "consistency": {
            "mean_share_std": round(statistics.mean(spread), 3),
            "stable_share": round(stable, 3),
            "kappa_between_passes": consistency_kappa,
        },
        "inter_model": {
            "kappa_fully_supported": inter.kappa,
            "accuracy_fully_supported": inter.accuracy,
            "mean_abs_share_gap": round(mean_gap, 3),
        },
        "planted": {
            "examples": len(planted_sample),
            "clean_mean": round(
                statistics.mean(clean[example.id] for example in planted_sample), 3
            ),
            "corrupted_mean": round(statistics.mean(corrupted.values()), 3),
            "detection_recall": round(sum(detected) / len(detected), 3),
        },
        "quotes": {
            "rejected": rejected,
            "statements": statements_total,
            "rejected_share": round(rejected / statements_total, 3) if statements_total else 0.0,
        },
        "cost_rub": round(cost, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(report), encoding="utf-8")
    args.out.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(render(report))
    return 0


def render(report: dict[str, object]) -> str:
    c = report["consistency"]
    i = report["inter_model"]
    p = report["planted"]
    assert isinstance(c, dict) and isinstance(i, dict) and isinstance(p, dict)
    return (
        f"# Judge reliability: {report['judge']} vs {report['second_judge']}\n\n"
        f"- examples: {report['examples']}\n"
        f"- quotes rejected as not found in context: {report['quotes']['rejected']}"
        f" of {report['quotes']['statements']} ({report['quotes']['rejected_share']})\n"
        f"- cost: {report['cost_rub']} RUB\n\n"
        "## Self-consistency (temperature 0.7, repeated passes)\n\n"
        f"- mean standard deviation of the supported share: {c['mean_share_std']}\n"
        f"- share of examples stable within 0.1: {c['stable_share']}\n"
        f"- kappa between passes on fully supported: {c['kappa_between_passes']}\n\n"
        "## Second model on the same answers\n\n"
        f"- kappa on fully supported: {i['kappa_fully_supported']}\n"
        f"- accuracy: {i['accuracy_fully_supported']}\n"
        f"- mean absolute gap of the supported share: {i['mean_abs_share_gap']}\n\n"
        "## Planted errors (swapped contexts)\n\n"
        f"- supported share, real contexts: {p['clean_mean']}\n"
        f"- supported share, swapped contexts: {p['corrupted_mean']}\n"
        f"- detection recall (drop > {DETECTION_MARGIN}): {p['detection_recall']}\n"
    )


if __name__ == "__main__":
    raise SystemExit(main())
