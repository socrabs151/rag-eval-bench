"""Bootstrap CI helpers of scripts/judge_reliability.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "judge_reliability.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("judge_reliability", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bootstrap_ci_is_deterministic_and_contains_the_statistic() -> None:
    module = _load_module()
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]

    one = module.bootstrap_ci(values, module._mean_statistic)
    two = module.bootstrap_ci(values, module._mean_statistic)

    assert one == two
    point = module._mean_statistic(values)
    assert one[0] <= point <= one[1]


def test_bootstrap_ci_of_kappa_on_perfect_agreement_is_a_point() -> None:
    module = _load_module()
    pairs = [(1, 1), (0, 0), (1, 1), (0, 0)]

    low, high = module.bootstrap_ci(pairs, module._kappa_statistic)

    assert module._kappa_statistic(pairs) == 1.0
    assert low == high == 1.0


def test_bootstrap_ci_rejects_empty_observations() -> None:
    import pytest

    module = _load_module()

    with pytest.raises(ValueError, match="at least one observation"):
        module.bootstrap_ci([], module._mean_statistic)


def test_with_ci_formats_the_interval() -> None:
    module = _load_module()

    assert module._with_ci(0.186, (-0.1, 0.4)) == "0.186 [-0.1, 0.4]"
    assert module._with_ci(0.5, None) == "0.5"
