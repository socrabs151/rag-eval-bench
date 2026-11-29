"""Export a labelling set for the judge and score it against human labels.

    python scripts/calibrate_judge.py --run artifacts/runs/<run>.json \\
        --out data/labels/scifact-120.csv

Fill `human_faithfulness` and `human_relevance` with 0, 1 or 2, then:

    python scripts/calibrate_judge.py --run artifacts/runs/<run>.json \\
        --out data/labels/scifact-120.csv --evaluate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_eval_bench.evaluation.calibration import (  # noqa: E402
    build_rows,
    evaluate_labels,
    read_labels,
    render_markdown,
    write_csv,
    write_xlsx,
)
from rag_eval_bench.schemas import RunRecord  # noqa: E402
from rag_eval_bench.storage import Store  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="run JSON from artifacts/runs")
    parser.add_argument("--data-dir", type=Path, default=Path("datasets/scifact"))
    parser.add_argument("--out", type=Path, default=Path("data/labels/scifact-120.csv"))
    parser.add_argument("--n", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--stratify",
        action="store_true",
        help="keep all examples the judge scored below the maximum",
    )
    parser.add_argument(
        "--blind",
        action="store_true",
        help="omit the judge columns so the labeler cannot anchor on them",
    )
    parser.add_argument(
        "--format",
        default="csv",
        choices=["csv", "xlsx"],
        help="export format: csv (committed) or xlsx (Excel with dropdowns)",
    )
    parser.add_argument("--evaluate", action="store_true", help="read the CSV and report agreement")
    parser.add_argument("--report", type=Path, default=Path("reports/judge-calibration.md"))
    args = parser.parse_args(argv)

    run = RunRecord.model_validate_json(args.run.read_text(encoding="utf-8"))
    if args.evaluate:
        scores = {
            example.id: (
                None if example.faithfulness is None else round(example.faithfulness * 2),
                None if example.relevance is None else round(example.relevance * 2),
            )
            for example in run.examples
        }
        report = evaluate_labels(read_labels(args.out), scores)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(render_markdown(report, args.run.stem), encoding="utf-8")
        args.report.with_suffix(".json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    store = Store(args.data_dir)
    rows = build_rows(run, store, args.n, args.seed, stratify=args.stratify)
    if args.format == "xlsx":
        write_xlsx(args.out.with_suffix(".xlsx"), rows)
        print(f"written {args.out.with_suffix('.xlsx')} with {len(rows)} examples")
        return 0
    write_csv(args.out, rows, blind=args.blind)
    print(f"written {args.out} with {len(rows)} examples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
