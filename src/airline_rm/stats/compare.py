"""Paired comparison of policies on common random numbers."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import t as student_t

from airline_rm.sim.engine import SimResult


@dataclass(frozen=True, slots=True)
class Interval:
    estimate: float
    low: float
    high: float

    @property
    def half_width(self) -> float:
        return (self.high - self.low) / 2


def paired_gain(policy: SimResult, baseline: SimResult, level: float = 0.95) -> Interval:
    """Relative gain in mean revenue over the baseline, with a delta-method t interval.

    The gain is a ratio of means, so its error is taken from ``policy - ratio * baseline``.
    """
    if (policy.scenario_hash, policy.seed) != (baseline.scenario_hash, baseline.seed):
        raise ValueError("paired comparison needs the same scenario and seed")
    a, b = policy.revenue, baseline.revenue
    if a.size != b.size or a.size < 2:
        raise ValueError("paired comparison needs equally many departures, at least two")
    base = float(b.mean())
    if base <= 0:
        raise ValueError("baseline revenue must be positive")
    ratio = float(a.mean()) / base
    error = float((a - ratio * b).std(ddof=1)) / np.sqrt(a.size) / base
    margin = float(student_t.ppf((1 + level) / 2, a.size - 1)) * error
    return Interval(ratio - 1, ratio - 1 - margin, ratio - 1 + margin)
