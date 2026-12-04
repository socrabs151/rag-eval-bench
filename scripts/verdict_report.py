"""Verdict accuracy on a run that carries gold labels.

python scripts/verdict_report.py --run artifacts/runs/<run>.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_eval_bench.evaluation.verdicts import (  # noqa: E402
    VERDICTS,
    accuracy,
    confusion,
)
from rag_eval_bench.schemas import RunRecord  # noqa: E402


def build(run: RunRecord) -> dict[str, object]:
    pairs = [(example.reference_label, example.verdict) for example in run.examples]
    labelled = [pair for pair in pairs if pair[0]]
    parsed = [(gold, predicted) for gold, predicted in labelled if predicted]
    table = confusion(parsed)
    per_class = {}
    for label in VERDICTS:
        tp = table[label][label]
        fp = sum(table[other][label] for other in VERDICTS if other != label)
        fn = sum(table[label][other] for other in VERDICTS if other != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
        }
    return {
        "run": run.id,
        "dataset": run.dataset,
        "questions": len(pairs),
        "labelled": len(labelled),
        "parsed": len(parsed),
        "accuracy": round(accuracy(parsed), 3),
        "macro_f1": round(sum(item["f1"] for item in per_class.values()) / len(per_class), 3),
        "per_class": per_class,
        "confusion": table,
    }


def render(report: dict[str, object]) -> str:
    table = report["confusion"]
    assert isinstance(table, dict)
    lines = [
        f"# Verdict accuracy: {report['run']}",
        "",
        f"- dataset: {report['dataset']}",
        f"- questions: {report['questions']}, with a gold label: {report['labelled']}",
        f"- answers with a parsed verdict: {report['parsed']}",
        f"- **accuracy: {report['accuracy']}**",
        "",
        "| gold \\ predicted | " + " | ".join(VERDICTS) + " |",
        "|---|" + "---:|" * len(VERDICTS),
    ]
    for gold in VERDICTS:
        cells = [str(table.get(gold, {}).get(predicted, 0)) for predicted in VERDICTS]
        lines.append(f"| {gold} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(f"Macro-F1: {report['macro_f1']}")
    lines.append("")
    lines.append("| Class | precision | recall | F1 |")
    lines.append("|---|---:|---:|---:|")
    for label in VERDICTS:
        item = report["per_class"][label]
        lines.append(f"| {label} | {item['precision']} | {item['recall']} | {item['f1']} |")
    lines.append("")
    lines.append("Unparsed answers are excluded from the matrix and counted above.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("reports/scifact-verdicts.md"))
    args = parser.parse_args(argv)

    run = RunRecord.model_validate_json(args.run.read_text(encoding="utf-8"))
    report = build(run)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(report), encoding="utf-8")
    args.out.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(render(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
