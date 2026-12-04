from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from ..text import tokenize

METRIC_DIRECTIONS = {
    "recall_at_5": "maximize",
    "mrr_at_5": "maximize",
    "f1": "maximize",
    "faithfulness": "maximize",
    "latency_ms": "minimize",
}


def exact_match(prediction: str, reference: str) -> float:
    return 1.0 if tokenize(prediction) == tokenize(reference) else 0.0


def token_f1(prediction: str, reference: str) -> float:
    predicted = tokenize(prediction)
    expected = tokenize(reference)
    if not predicted and not expected:
        return 1.0
    if not predicted or not expected:
        return 0.0
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2 * precision * recall / (precision + recall)


def recall_at_k(retrieved_ids: Sequence[str], gold_ids: Sequence[str], k: int) -> float:
    """Classical recall@k: the share of gold documents found within the top-k.

    With a single gold document per query this coincides with the binary
    "at least one relevant hit" definition; with several gold documents it
    stays a true recall instead of collapsing to 1.0 on any hit.
    """

    if not gold_ids:
        return 0.0
    return len(set(retrieved_ids[:k]) & set(gold_ids)) / len(gold_ids)


def reciprocal_rank(
    retrieved_ids: Sequence[str], gold_ids: Sequence[str], cut: int | None = None
) -> float:
    gold = set(gold_ids)
    for position, doc_id in enumerate(retrieved_ids, start=1):
        if cut is not None and position > cut:
            break
        if doc_id in gold:
            return 1.0 / position
    return 0.0
