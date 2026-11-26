from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class AgreementReport:
    n: int
    kappa: float
    accuracy: float
    confusion: dict[tuple[int, int], int]


def cohens_kappa(first: Sequence[int], second: Sequence[int]) -> float:
    """Unweighted Cohen's kappa for two label sequences of equal length."""

    if len(first) != len(second):
        raise ValueError("label sequences must have the same length")
    if not first:
        raise ValueError("at least one label is required")

    total = len(first)
    observed = sum(1 for a, b in zip(first, second, strict=True) if a == b) / total
    first_counts = Counter(first)
    second_counts = Counter(second)
    expected = sum(
        (first_counts[label] / total) * (second_counts[label] / total)
        for label in set(first_counts) | set(second_counts)
    )
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def agreement(first: Sequence[int], second: Sequence[int]) -> AgreementReport:
    confusion: Counter[tuple[int, int]] = Counter()
    for a, b in zip(first, second, strict=True):
        confusion[(a, b)] += 1
    matches = sum(count for (a, b), count in confusion.items() if a == b)
    return AgreementReport(
        n=len(first),
        kappa=round(cohens_kappa(first, second), 3),
        accuracy=round(matches / len(first), 3) if first else 0.0,
        confusion=dict(sorted(confusion.items())),
    )
