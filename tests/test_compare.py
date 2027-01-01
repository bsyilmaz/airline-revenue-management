import numpy as np
import pytest

from airline_rm.sim.engine import SimResult
from airline_rm.stats.compare import paired_gain


def result(revenue: object, seed: int = 1) -> SimResult:
    r = np.asarray(revenue, dtype=float)
    return SimResult("x", "h", seed, r, np.zeros_like(r), 100)


def test_proportional_gain_has_no_uncertainty() -> None:
    base = np.array([100.0, 200.0, 300.0])
    gain = paired_gain(result(1.1 * base), result(base))
    assert gain.estimate == pytest.approx(0.1)
    assert gain.half_width == pytest.approx(0, abs=1e-12)


def test_interval_covers_the_truth_about_95_percent_of_the_time() -> None:
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(1000):
        base = rng.normal(100, 10, 200)
        policy = base + rng.normal(5, 8, 200)
        gain = paired_gain(result(policy), result(base))
        hits += gain.low <= 0.05 <= gain.high
    assert 0.93 <= hits / 1000 <= 0.97


def test_unpaired_runs_are_refused() -> None:
    with pytest.raises(ValueError, match="same scenario and seed"):
        paired_gain(result([1, 2], seed=1), result([1, 2], seed=2))
