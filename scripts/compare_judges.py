"""Agreement between two judges on the same answers.

    python scripts/compare_judges.py --run artifacts/runs/<run>.json \
        --other reports/judge-b.json --out reports/judge-agreement.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_eval_bench.evaluation.agreement import agreement  # noqa: E402
from rag_eval_bench.schemas import RunRecord  # noqa: E402


def compare(run: RunRecord, other: dict) -> dict[str, object]:
    scores = other.get("examples", {})
    report: dict[str, object] = {
        "run": run.id,
        "second_judge": other.get("judge"),
        "cost_rub": other.get("cost_rub"),
    }
    for rubric, field in (("faithfulness", "faithfulness"), ("relevance", "relevance")):
        first: list[int] = []
        second: list[int] = []
        for example in run.examples:
            value = getattr(example, field)
            entry = scores.get(example.id)
            if value is None or not entry:
                continue
            first.append(round(value * 2))
            second.append(int(entry[field]))
        if not first:
            report[rubric] = None
            continue
        result = agreement(first, second)
        report[rubric] = {
            "n": result.n,
            "kappa": result.kappa,
            "accuracy": result.accuracy,
            "confusion": {f"{a}->{b}": count for (a, b), count in result.confusion.items()},
        }
    return report


def render(report: dict[str, object]) -> str:
    lines = [
        f"# Inter-judge agreement: {report['run']} vs {report['second_judge']}",
        "",
        "Cohen's kappa (unweighted) between the run judge and the second model,",
        "computed on the same answers.",
        "",
        "| Rubric | n | kappa | accuracy |",
        "|---|---:|---:|---:|",
    ]
    for rubric in ("faithfulness", "relevance"):
        entry = report.get(rubric)
        if not isinstance(entry, dict):
            lines.append(f"| {rubric} | 0 | — | — |")
            continue
        lines.append(f"| {rubric} | {entry['n']} | {entry['kappa']} | {entry['accuracy']} |")
    lines.append("")
    lines.append("Pairs are `first judge->second judge`.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--other", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("reports/judge-agreement.md"))
    args = parser.parse_args(argv)

    run = RunRecord.model_validate_json(args.run.read_text(encoding="utf-8"))
    other = json.loads(args.other.read_text(encoding="utf-8"))
    report = compare(run, other)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(report), encoding="utf-8")
    args.out.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(render(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
