from __future__ import annotations

import re

VERDICTS = ("SUPPORT", "CONTRADICT", "NOINFO")

_VERDICT_LINE = re.compile(r"verdict\s*[:\-]\s*(?P<value>[A-Za-z ]{3,40})", re.IGNORECASE)
_PATTERNS = (
    (re.compile(r"\bcontradict|\brefut", re.IGNORECASE), "CONTRADICT"),
    (re.compile(r"not enough information|\bno info|insufficient", re.IGNORECASE), "NOINFO"),
    (re.compile(r"\bsupport", re.IGNORECASE), "SUPPORT"),
)


def parse_verdict(text: str) -> str | None:
    """Read a claim verdict from an answer.

    The prompt asks for ``Verdict: SUPPORT|CONTRADICT|NOT ENOUGH INFORMATION``
    on the first line; the fallback scans the text for the first mentioned
    verdict. Negated mentions ("cannot confirm") are ignored.
    """

    if not text:
        return None
    match = _VERDICT_LINE.search(text)
    if match:
        value = match.group("value").strip().upper()
        if "CONTRADICT" in value or "REFUT" in value:
            return "CONTRADICT"
        if "NOT ENOUGH" in value or "INSUFFICI" in value or "NOINFO" in value:
            return "NOINFO"
        if "SUPPORT" in value:
            return "SUPPORT"
    lowered = text.lower()
    if re.search(r"(not|never|cannot|can't|does not)\s+(be\s+)?support", lowered):
        return "NOINFO"
    if re.search(r"no evidence", lowered):
        return "NOINFO"
    for pattern, verdict in _PATTERNS:
        if pattern.search(text):
            return verdict
    return None


def confusion(pairs: list[tuple[str, str]]) -> dict[str, dict[str, int]]:
    """Rows: gold label, columns: predicted label; unparsed answers are skipped."""

    table = {gold: {pred: 0 for pred in VERDICTS} for gold in VERDICTS}
    for gold, predicted in pairs:
        if gold in table and predicted in table[gold]:
            table[gold][predicted] += 1
    return table


def accuracy(pairs: list[tuple[str, str]]) -> float:
    if not pairs:
        return 0.0
    return sum(1 for gold, predicted in pairs if gold == predicted) / len(pairs)


def normalize_label(label: str) -> str:
    value = label.strip().upper()
    if value in {"SUPPORT", "SUPPORTS"}:
        return "SUPPORT"
    if value in {"CONTRADICT", "CONTRADICTS", "REFUTE", "REFUTES"}:
        return "CONTRADICT"
    return "NOINFO"
