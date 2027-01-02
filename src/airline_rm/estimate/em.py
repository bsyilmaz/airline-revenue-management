"""Recover demand from sales that were cut off when a class closed.

Sales of a closed class say only that demand was *at least* that high. Averaging them as if
they were demand underestimates it, and the next forecast then protects too few seats.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm, poisson

from airline_rm.api.errors import AirlineRMError

MAX_ITERATIONS = 500
TOLERANCE = 1e-6


class EstimationError(AirlineRMError, ValueError):
    """The data do not identify the demand."""


@dataclass(frozen=True, slots=True)
class DemandEstimate:
    mean: float
    std: float
    iterations: int


def _validated(
    sales: ArrayLike, closed: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    x = np.asarray(sales, dtype=np.float64)
    c = np.asarray(closed, dtype=np.bool_)
    if x.ndim != 1 or x.shape != c.shape or x.size == 0:
        raise EstimationError("sales and closed must be equally long, non-empty vectors")
    if not np.isfinite(x).all() or (x < 0).any():
        raise EstimationError("sales must be finite and non-negative")
    if c.all():
        raise EstimationError("every observation is censored: demand has no upper estimate")
    return x, c


def em_poisson(sales: ArrayLike, closed: ArrayLike) -> DemandEstimate:
    """Poisson demand; a closed class means ``demand >= sales``."""
    x, closed_mask = _validated(sales, closed)
    at_least = x[closed_mask]
    open_total = float(x[~closed_mask].sum())
    mu = max(float(x.mean()), 1e-3)
    for iteration in range(1, MAX_ITERATIONS + 1):
        # E[X | X >= c] = mu P(X >= c - 1) / P(X >= c), with P(X >= k) = sf(k - 1)
        log_ratio = poisson.logsf(at_least - 2, mu) - poisson.logsf(at_least - 1, mu)
        new = (open_total + float((mu * np.exp(log_ratio)).sum())) / x.size
        if abs(new - mu) <= TOLERANCE * max(mu, 1e-12):
            return DemandEstimate(new, float(np.sqrt(new)), iteration)
        mu = new
        if mu <= 0:
            return DemandEstimate(0.0, 0.0, iteration)
    raise EstimationError("Poisson EM did not converge")


def em_normal(sales: ArrayLike, closed: ArrayLike) -> DemandEstimate:
    """Normal demand, the classic airline method. Treats counts as continuous."""
    x, closed_mask = _validated(sales, closed)
    if (~closed_mask).sum() < 2:
        raise EstimationError("normal EM needs at least two uncensored observations")
    c = x[closed_mask]
    mu, sigma = float(x[~closed_mask].mean()), float(x[~closed_mask].std())
    if sigma == 0:
        sigma = max(1e-3, float(x.std()))
    first, second = x.copy(), x**2
    for iteration in range(1, MAX_ITERATIONS + 1):
        alpha = (c - mu) / sigma
        hazard = np.exp(norm.logpdf(alpha) - norm.logsf(alpha))
        first[closed_mask] = mu + sigma * hazard
        second[closed_mask] = mu**2 + sigma**2 + sigma * hazard * (c + mu)
        new_mu = float(first.mean())
        new_sigma = float(np.sqrt(max(float(second.mean()) - new_mu**2, 1e-12)))
        moved = abs(new_mu - mu) + abs(new_sigma - sigma)
        mu, sigma = new_mu, new_sigma
        if moved <= TOLERANCE * (abs(mu) + sigma):
            return DemandEstimate(mu, sigma, iteration)
    raise EstimationError("normal EM did not converge")
