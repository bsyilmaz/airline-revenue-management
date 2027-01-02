"""Demand estimate from the share of the season in which a class was open."""

import numpy as np
from numpy.typing import ArrayLike

from airline_rm.estimate.em import DemandEstimate, EstimationError


def exposure_estimate(sales: ArrayLike, open_share: ArrayLike) -> DemandEstimate:
    """Total sales divided by total exposure.

    ``open_share`` is the fraction of a departure's demand that is expected to arrive while the
    class is open, read from the booking curve. For Poisson arrivals with a known curve this is
    the maximum likelihood estimate, and it works even if the class closed on every departure.
    """
    x = np.asarray(sales, dtype=np.float64)
    share = np.asarray(open_share, dtype=np.float64)
    if x.shape != share.shape or x.ndim != 1 or x.size == 0:
        raise EstimationError("sales and open_share must be equally long, non-empty vectors")
    if (x < 0).any() or (share < 0).any() or (share > 1 + 1e-12).any():
        raise EstimationError("sales must be non-negative and shares between 0 and 1")
    if ((share == 0) & (x > 0)).any():
        raise EstimationError("sales are impossible without exposure")
    total = float(share.sum())
    if total == 0:
        raise EstimationError("the class was never open")
    mean = float(x.sum()) / total
    return DemandEstimate(mean, float(np.sqrt(mean)), 1)
