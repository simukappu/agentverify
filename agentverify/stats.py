"""The few statistics agentverify reports: Wilson intervals, pass@k and pass^k, Cohen's kappa, and how soon a schedule of checks finds a failure."""

from __future__ import annotations

import math
from typing import Sequence


def wilson(passed: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """The Wilson score interval (95% by default) for *passed* of *n*."""
    if n == 0:
        return 0.0, 1.0
    rate = passed / n
    center = (rate + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (0.0 if passed == 0 else center - half), (1.0 if passed == n else center + half)


def pass_at_k(passed: int, n: int, k: int) -> float:
    """The unbiased estimate of the chance that at least one of *k* runs passes, from *passed* of *n*."""
    return 1.0 - math.comb(n - passed, k) / math.comb(n, k)


def pass_hat_k(passed: int, n: int, k: int) -> float:
    """The unbiased estimate of the chance that all *k* runs pass (pass^k), from *passed* of *n*."""
    return math.comb(passed, k) / math.comb(n, k)


def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Cohen's kappa between two raters' yes/no verdicts on the same items."""
    n = len(a)
    if n == 0 or n != len(b):
        raise ValueError("cohen_kappa needs two lists of verdicts of the same, non-zero length")
    observed = sum(x == y for x, y in zip(a, b)) / n
    yes_a, yes_b = sum(a) / n, sum(b) / n
    expected = yes_a * yes_b + (1 - yes_a) * (1 - yes_b)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)
