"""Audit how gold verdicts are joined onto the SciFact questions.

Checks that claim texts are unique, that labels do not collide, and that every
question has a gold document in the corpus.
"""

from __future__ import annotations

import json
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/scifact"
OUT = ROOT / "reports/scifact-labels-audit.md"


def claim_label(row: dict) -> str:
    marks = {
        entry.get("label") for entries in (row.get("evidence") or {}).values() for entry in entries
    }
    if "SUPPORT" in marks:
        return "SUPPORT"
    if "CONTRADICT" in marks:
        return "CONTRADICT"
    return "NOINFO"


def main() -> int:
    with tarfile.open(DATA / "_source/data.tar.gz") as tar:
        member = tar.extractfile("data/claims_dev.jsonl")
        assert member is not None
        claims = [
            json.loads(line) for line in member.read().decode("utf-8").splitlines() if line.strip()
        ]

    by_text: dict[str, set[str]] = defaultdict(set)
    for row in claims:
        by_text[row["claim"].strip().lower()].add(claim_label(row))
    duplicates = {text: labels for text, labels in by_text.items() if len(labels) > 1}

    questions = [
        json.loads(line)
        for line in (DATA / "questions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    corpus_ids = {
        json.loads(line)["id"]
        for line in (DATA / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    missing_labels = sum(1 for q in questions if not q.get("reference_label"))
    missing_gold = sum(
        1 for q in questions if any(doc not in corpus_ids for doc in q.get("gold_doc_ids", []))
    )
    texts = Counter(q["question"].strip().lower() for q in questions)
    repeated = {text: count for text, count in texts.items() if count > 1}
    distribution = Counter(q.get("reference_label") for q in questions)

    lines = [
        "# SciFact label provenance audit",
        "",
        f"- claims_dev rows: {len(claims)}",
        f"- distinct claim texts: {len(by_text)}, with conflicting labels: {len(duplicates)}",
        f"- questions: {len(questions)}, without a gold label: {missing_labels}",
        f"- questions with a gold document missing from the corpus: {missing_gold}",
        f"- repeated question texts: {len(repeated)}",
        f"- label distribution: {dict(distribution)}",
        "",
    ]
    if duplicates:
        lines.append("## Conflicting claim texts")
        lines.extend(
            f"- {text[:120]}: {sorted(labels)}" for text, labels in list(duplicates.items())[:20]
        )
        lines.append("")
    lines.append(
        "Join is by normalised claim text; the audit fails if any text maps to two labels."
    )
    text = "\n".join(lines) + "\n"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(text)
    return 1 if (duplicates or missing_labels or missing_gold or repeated) else 0


if __name__ == "__main__":
    sys.exit(main())
