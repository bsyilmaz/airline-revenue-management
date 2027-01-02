import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.stats import binom

from airline_rm.overbook.static import authorised_bookings, expected_denied


def direct_denied(bookings: int, capacity: int, show: float) -> float:
    k = np.arange(bookings + 1)
    return float((np.maximum(k - capacity, 0) * binom.pmf(k, bookings, show)).sum())


@given(st.integers(0, 40), st.integers(0, 30), st.floats(0.05, 1))
def test_incremental_formula_equals_direct_expectation(y: int, c: int, show: float) -> None:
    assert expected_denied(y, c, show) == pytest.approx(direct_denied(y, c, show), abs=1e-9)


@given(st.integers(1, 30), st.floats(0.6, 1), st.floats(0, 200), st.floats(300, 2000))
def test_limit_maximises_expected_profit(c: int, show: float, gain: float, cost: float) -> None:
    if gain >= 0.99 * show * cost:
        return
    limit = authorised_bookings(c, show, gain, cost)
    profits = [gain * y - cost * direct_denied(y, c, show) for y in range(limit + 30)]
    assert profits[limit] >= max(profits) - 1e-6


def test_everyone_shows_up_means_no_overbooking() -> None:
    assert authorised_bookings(100, 1.0, 100, 800) == 100


def test_more_no_shows_allow_more_bookings() -> None:
    limits = [authorised_bookings(100, s, 100, 800) for s in (0.98, 0.92, 0.86)]
    assert limits == sorted(limits)
    assert limits[0] < limits[-1]


def test_unbounded_case_is_refused() -> None:
    with pytest.raises(ValueError, match="no finite limit"):
        authorised_bookings(10, 0.5, 900, 1000)
