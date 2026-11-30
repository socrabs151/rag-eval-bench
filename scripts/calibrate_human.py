"""Reproduce the human kappa for the 21 labelled statements."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_eval_bench.evaluation.agreement import agreement  # noqa: E402


def load(
    human_path: Path, judge_path: Path
) -> tuple[list[int], list[int], list[int], list[int], int]:
    human = json.loads(human_path.read_text(encoding="utf-8"))["answers"]
    judge = json.loads(judge_path.read_text(encoding="utf-8"))
    raw_human: list[int] = []
    raw_judge: list[int] = []
    strict_judge: list[int] = []
    absence = 0
    for sid, value in human.items():
        if value == "unsure" or sid not in judge:
            continue
        raw_human.append(1 if value == "yes" else 0)
        supported = 1 if judge[sid]["supported"] else 0
        raw_judge.append(supported)
        is_absence = "no matching passage" in (judge[sid].get("quote") or "").lower()
        absence += int(is_absence)
        strict_judge.append(0 if is_absence else supported)
    return raw_human, raw_judge, raw_human, strict_judge, absence


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human", type=Path, default=Path("data/labels/scifact-21-human.json"))
    parser.add_argument("--judge", type=Path, default=Path("data/labels/scifact-21-judge.json"))
    parser.add_argument("--out", type=Path, default=Path("reports/judge-calibration.md"))
    args = parser.parse_args(argv)

    human, raw, _, strict, absence = load(args.human, args.judge)
    raw_report = agreement(human, raw)
    strict_report = agreement(human, strict)
    lines = [
        "# Human calibration: 21 statements",
        "",
        "Labels were made by hand on machine-translated text; English originals were available.",
        "",
        "| Variant | n | kappa | accuracy |",
        "|---|---:|---:|---:|",
        f"| Judge as produced | {raw_report.n} | {raw_report.kappa} | {raw_report.accuracy} |",
        f"| Absence claims excluded | {strict_report.n} | {strict_report.kappa} | "
        f"{strict_report.accuracy} |",
        "",
        f"Absence markers among positive judgements: {absence}.",
        "",
        "Below 0.6 on 100+ labels the judge stays experimental.",
    ]
    text = "\n".join(lines) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    args.out.with_suffix(".json").write_text(
        json.dumps(
            {
                "n": raw_report.n,
                "raw": {"kappa": raw_report.kappa, "accuracy": raw_report.accuracy},
                "without_absence": {
                    "kappa": strict_report.kappa,
                    "accuracy": strict_report.accuracy,
                },
                "absence_markers": absence,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
