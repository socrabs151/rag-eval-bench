from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

from ..schemas import RunRecord
from ..storage import Store
from .agreement import agreement

FIELDS = [
    "id",
    "question",
    "answer",
    "context",
    "judge_faithfulness",
    "judge_relevance",
    "human_faithfulness",
    "human_relevance",
    "notes",
]


@dataclass(frozen=True)
class LabelRow:
    id: str
    question: str
    answer: str
    context: str
    judge_faithfulness: int | None
    judge_relevance: int | None


def to_score(value: float | None) -> int | None:
    return None if value is None else round(value * 2)


def build_rows(
    run: RunRecord, store: Store, sample: int, seed: int, *, stratify: bool = False
) -> list[LabelRow]:
    """Pick a deterministic sample of examples and attach their top contexts.

    With `stratify` every example the judge scored below the maximum is kept
    and the rest of the budget is filled at random, so the sample carries enough
    disagreement to measure kappa.
    """

    by_id = {doc.id: doc for doc in store.corpus}
    rng = random.Random(seed)
    if stratify:
        hard = [
            example
            for example in run.examples
            if (to_score(example.faithfulness) or 2) < 2 or (to_score(example.relevance) or 2) < 2
        ]
        hard_ids = {example.id for example in hard}
        rest = [example for example in run.examples if example.id not in hard_ids]
        if len(hard) >= sample:
            chosen = rng.sample(hard, sample)
        else:
            chosen = hard + rng.sample(rest, min(sample - len(hard), len(rest)))
    else:
        chosen = rng.sample(run.examples, min(sample, len(run.examples)))
    chosen.sort(key=lambda example: example.id)
    rows = []
    for example in chosen:
        contexts = [by_id[doc_id].text for doc_id in example.retrieved_ids if doc_id in by_id]
        rows.append(
            LabelRow(
                id=example.id,
                question=example.question,
                answer=example.answer,
                context="\n\n".join(contexts)[:1500],
                judge_faithfulness=to_score(example.faithfulness),
                judge_relevance=to_score(example.relevance),
            )
        )
    return rows


def write_csv(path: Path, rows: list[LabelRow], *, blind: bool = False) -> None:
    """Write a CSV that Excel opens correctly: UTF-8 with BOM, human columns empty.

    `blind` drops the judge columns, so the person labelling cannot anchor on
    the machine score.
    """

    fields = [field for field in FIELDS if not (blind and field.startswith("judge_"))]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            record = {
                "id": row.id,
                "question": row.question,
                "answer": row.answer,
                "context": row.context,
                "judge_faithfulness": _blank(row.judge_faithfulness),
                "judge_relevance": _blank(row.judge_relevance),
                "human_faithfulness": "",
                "human_relevance": "",
                "notes": "",
            }
            writer.writerow({key: value for key, value in record.items() if key in fields})


def write_xlsx(path: Path, rows: list[LabelRow]) -> None:
    """Write the same table as an Excel workbook with inputs constrained to 0-2."""

    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "labels"
    header = [field for field in FIELDS if not field.startswith("judge_")]
    sheet.append(header)
    for row in rows:
        sheet.append(
            [
                row.id,
                row.question,
                row.answer,
                row.context,
                None,
                None,
                None,
            ]
        )

    widths = {"A": 7, "B": 42, "C": 60, "D": 60, "E": 13, "F": 13, "G": 28}
    for column, width in widths.items():
        sheet.column_dimensions[column].width = width
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", start_color="5B80A8")
    for row in sheet.iter_rows(min_row=2, min_col=2, max_col=4):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for row in sheet.iter_rows(min_row=2, min_col=5, max_col=6):
        for cell in row:
            cell.alignment = Alignment(horizontal="center")

    validation = DataValidation(type="list", formula1="'0,1,2'", allow_blank=True)
    sheet.add_data_validation(validation)
    validation.add(f"E2:F{len(rows) + 1}")

    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = f"A1:G{len(rows) + 1}"
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)


def read_labels(path: Path) -> list[dict[str, str]]:
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook

        workbook = load_workbook(path, read_only=True, data_only=True)
        sheet = workbook.active
        rows = list(sheet.iter_rows(values_only=True))
        if not rows:
            return []
        header = [str(cell) if cell is not None else "" for cell in rows[0]]
        return [
            {
                key: ("" if value is None else str(value))
                for key, value in zip(header, row, strict=False)
            }
            for row in rows[1:]
        ]
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def evaluate_labels(
    rows: list[dict[str, str]],
    judge_scores: dict[str, tuple[int | None, int | None]] | None = None,
) -> dict[str, object]:
    """Cohen's kappa between the human labels and the judge, per rubric."""

    labelled = sum(1 for row in rows if (row.get("human_faithfulness") or "").strip())
    report: dict[str, object] = {"labelled": labelled}
    for rubric in ("faithfulness", "relevance"):
        humans: list[int] = []
        judges: list[int] = []
        for row in rows:
            human = _int(row.get(f"human_{rubric}", ""), f"human_{rubric}", 0)
            fallback = None
            if judge_scores is not None:
                fallback = judge_scores.get(row["id"], (None, None))[
                    0 if rubric == "faithfulness" else 1
                ]
            judge = _int(row.get(f"judge_{rubric}", ""), f"judge_{rubric}", 0, fallback)
            if human is None or judge is None:
                continue
            humans.append(human)
            judges.append(judge)
        if not humans:
            report[rubric] = None
            continue
        result = agreement(humans, judges)
        report[rubric] = {
            "n": result.n,
            "kappa": result.kappa,
            "accuracy": result.accuracy,
            "confusion": {f"{a}->{b}": count for (a, b), count in result.confusion.items()},
        }
    return report


def render_markdown(report: dict[str, object], run_name: str) -> str:
    lines = [
        f"# Judge calibration: {run_name}",
        "",
        "Human labels on the 0-2 rubric against the judge, Cohen's kappa (unweighted).",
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
    lines.append("Confusion pairs are written as `human->judge`.")
    return "\n".join(lines) + "\n"


def _blank(value: int | None) -> str:
    return "" if value is None else str(value)


def _int(value: str | None, field: str, index: int, fallback: int | None = None) -> int | None:
    text = (value or "").strip()
    if not text:
        return fallback
    try:
        number = int(text)
    except ValueError as error:
        raise ValueError(f"{field} must be an integer, row {index + 2}") from error
    if not 0 <= number <= 2:
        raise ValueError(f"{field} must be 0, 1 or 2, row {index + 2}: {number}")
    return number
