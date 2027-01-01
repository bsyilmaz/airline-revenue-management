"""Booking curves: when demand arrives during the selling season."""

from collections.abc import Sequence

import numpy as np
from scipy.stats import beta

from airline_rm.api.errors import ScenarioError
from airline_rm.api.scenario import FloatArray


def beta_rates(
    means: Sequence[float], shapes: Sequence[tuple[float, float]], periods: int
) -> FloatArray:
    """Spread expected demand over periods with a Beta curve on the elapsed sales fraction.

    Uses differences of the cumulative curve, so each column sums to its mean exactly.
    """
    if len(means) != len(shapes):
        raise ScenarioError("means and shapes must have the same length")
    if periods < 1:
        raise ScenarioError("periods must be at least 1")
    edges = np.linspace(0.0, 1.0, periods + 1)
    columns = [m * np.diff(beta.cdf(edges, a, b)) for m, (a, b) in zip(means, shapes, strict=True)]
    return np.column_stack(columns)
