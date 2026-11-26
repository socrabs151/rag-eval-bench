from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from statistics import mean as _mean

DEFAULT_ITERATIONS = 2000
DEFAULT_SEED = 42


def bootstrap_ci(
    values: Sequence[float],
    *,
    iterations: int = DEFAULT_ITERATIONS,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean."""

    if not values:
        raise ValueError("at least one value is required")
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")

    rng = random.Random(seed)
    size = len(values)
    means = sorted(_mean(rng.choices(values, k=size)) for _ in range(iterations))
    alpha = (1.0 - confidence) / 2.0
    low = means[int(alpha * iterations)]
    high = means[min(iterations - 1, int((1.0 - alpha) * iterations))]
    return low, high


def paired_bootstrap(
    first: Sequence[float],
    second: Sequence[float],
    *,
    iterations: int = DEFAULT_ITERATIONS,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    """Two-sided paired bootstrap test on the difference of means (second - first)."""

    if len(first) != len(second):
        raise ValueError("paired samples must have the same length")
    if not first:
        raise ValueError("at least one pair is required")

    rng = random.Random(seed)
    size = len(first)
    observed = _mean(second) - _mean(first)
    diffs: list[float] = []
    for _ in range(iterations):
        indices = [rng.randrange(size) for _ in range(size)]
        diffs.append(
            _mean([second[index] for index in indices]) - _mean([first[index] for index in indices])
        )
    diffs.sort()
    alpha = (1.0 - confidence) / 2.0
    low = diffs[int(alpha * iterations)]
    high = diffs[min(iterations - 1, int((1.0 - alpha) * iterations))]

    if observed >= 0:
        extreme = sum(1 for value in diffs if value <= 0) / iterations
    else:
        extreme = sum(1 for value in diffs if value >= 0) / iterations
    p_value = min(1.0, 2.0 * extreme)
    return {"diff": observed, "low": low, "high": high, "p_value": p_value}


def summarize(
    values: Sequence[float],
    *,
    iterations: int = DEFAULT_ITERATIONS,
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    low, high = bootstrap_ci(values, iterations=iterations, seed=seed)
    return {"mean": _mean(values), "low": low, "high": high, "n": float(len(values))}


def format_interval(value: float, low: float, high: float, digits: int = 3) -> str:
    return f"{value:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


__all__ = [
    "bootstrap_ci",
    "format_interval",
    "paired_bootstrap",
    "summarize",
]

Statistic = Callable[[Sequence[float]], float]
