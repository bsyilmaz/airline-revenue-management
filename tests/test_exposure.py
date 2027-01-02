import numpy as np
import pytest

from airline_rm.estimate.em import EstimationError
from airline_rm.estimate.exposure import exposure_estimate


def test_hand_checked_case() -> None:
    # 10 sales over a full season and 5 over half a season both point to 10.
    assert exposure_estimate([10, 5], [1.0, 0.5]).mean == 10


def test_recovers_demand_when_every_departure_closed() -> None:
    rng = np.random.default_rng(3)
    limit = 8
    sales, share = [], []
    for _ in range(4000):
        arrivals = np.sort(rng.random(rng.poisson(20.0)))
        full = arrivals.size >= limit
        sales.append(limit if full else arrivals.size)
        share.append(arrivals[limit - 1] if full else 1.0)
    assert np.mean(np.array(sales) == limit) > 0.99
    assert exposure_estimate(sales, share).mean == pytest.approx(20.0, rel=0.02)


@pytest.mark.parametrize(
    ("sales", "share"), [([1], [0.0]), ([0], [0.0]), ([1], [1.5]), ([], []), ([-1], [1.0])]
)
def test_impossible_data_is_refused(sales: list[float], share: list[float]) -> None:
    with pytest.raises(EstimationError):
        exposure_estimate(sales, share)
