"""The few statistics agentverify reports: Wilson intervals, pass@k and pass^k, Cohen's kappa, and how soon a schedule of checks finds a failure."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import timedelta
from typing import Optional, Sequence, Union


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


_DURATION = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([hdw])\s*$")


def parse_duration(value: Union[str, timedelta]) -> timedelta:
    """``"12h"``, ``"30d"``, ``"2w"``, or a ``timedelta``."""
    if isinstance(value, timedelta):
        return value
    match = _DURATION.match(str(value))
    if not match:
        raise ValueError(f"a duration must look like 12h, 30d, or 2w; got {value!r}")
    amount, unit = float(match.group(1)), match.group(2)
    return timedelta(hours=amount) if unit == "h" else timedelta(days=amount * (7 if unit == "w" else 1))


@dataclass
class DetectionPower:
    """How soon a schedule of checks finds a failure that happens on a share *p* of runs.

    ``per_check``: the chance one check (``runs`` runs) sees it. ``expected_delay``: the expected time from the break to the check that sees it, the break falling anywhere between two checks (``None`` when no check can see it). ``miss_probability``: the chance no check in ``horizon`` sees it.
    """

    p: float
    every: timedelta
    runs: int
    per_check: float
    expected_delay: Optional[timedelta]
    horizon: Optional[timedelta] = None
    miss_probability: Optional[float] = None

    def to_dict(self) -> dict[str, object]:
        return {
            "p": self.p,
            "every_days": self.every / timedelta(days=1),
            "runs": self.runs,
            "per_check": round(self.per_check, 4),
            "expected_delay_days": None if self.expected_delay is None else round(self.expected_delay / timedelta(days=1), 2),
            "horizon_days": None if self.horizon is None else self.horizon / timedelta(days=1),
            "miss_probability": None if self.miss_probability is None else round(self.miss_probability, 4),
        }


def detection_power(p: float, every: Union[str, timedelta], runs: int = 1, horizon: Union[str, timedelta, None] = None) -> DetectionPower:
    """How soon checking every *every* with *runs* runs finds a failure on a share *p* of runs.

    A check sees the failure when at least one of its runs fails: 1 − (1 − p)^runs. Checks are independent, so the expected number until one sees it is 1 / that; the break falls anywhere in the interval before the first check, so the expected delay is every × (1 / per_check − 1/2). *p* is what the results file measured (1 − a test's or an assertion's pass rate), or the rate at which drift shows up.
    """
    if not 0 <= p <= 1:
        raise ValueError(f"p must be between 0 and 1, got {p}")
    if runs < 1:
        raise ValueError(f"runs must be at least 1, got {runs}")
    interval = parse_duration(every)
    if interval <= timedelta(0):
        raise ValueError(f"every must be longer than zero, got {every!r}")
    per_check = 1 - (1 - p) ** runs
    delay = None if per_check == 0 else interval * (1 / per_check - 0.5)
    window = None if horizon is None else parse_duration(horizon)
    missed = None if window is None else (1 - per_check) ** math.floor(window / interval)
    return DetectionPower(p, interval, runs, per_check, delay, window, missed)
