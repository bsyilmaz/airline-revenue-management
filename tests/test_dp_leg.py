from functools import cache
from itertools import product as cartesian

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from airline_rm.api.scenario import Product, Scenario
from airline_rm.control.dp_leg import solve_leg


def leg(fares: list[float], rates: list[list[float]], seats: int) -> Scenario:
    products = tuple(Product(f"P{i}", f, {"L": 1}) for i, f in enumerate(fares))
    return Scenario("t", {"L": seats}, products, np.array(rates))


def brute_force(fares: list[float], rates: list[list[float]], seats: int) -> float:
    """Independent oracle: enumerate every accept/reject set instead of using bid prices."""

    @cache
    def v(t: int, x: int) -> float:
        if t == len(rates) or x == 0:
            return 0.0
        idle = 1 - sum(rates[t])
        return max(
            idle * v(t + 1, x)
            + sum(
                lam * (fare + v(t + 1, x - 1) if accept else v(t + 1, x))
                for lam, fare, accept in zip(rates[t], fares, accepts, strict=True)
            )
            for accepts in cartesian([True, False], repeat=len(fares))
        )

    return v(0, seats)


def test_hand_computed_two_periods() -> None:
    # Period 1 is worth 0.5 * 100 = 50 per seat, so a 40 fare is refused in period 0.
    solution = solve_leg(leg([100, 40], [[0, 1], [0.5, 0]], 1))
    assert solution.bid_price[0, 1] == 50
    assert solution.expected_revenue == 50
    assert np.isinf(solution.bid_price[:, 0]).all()


rates_strategy = st.lists(
    st.tuples(st.floats(0, 0.5), st.floats(0, 0.5)).map(list), min_size=1, max_size=6
)


@given(rates_strategy, st.integers(0, 3), st.floats(1, 500), st.floats(1, 500))
def test_matches_brute_force(rates: list[list[float]], seats: int, a: float, b: float) -> None:
    exact = solve_leg(leg([a, b], rates, seats)).expected_revenue
    assert exact == pytest.approx(brute_force([a, b], rates, seats), rel=1e-9, abs=1e-9)


@given(rates_strategy, st.floats(0.1, 10))
def test_structure_of_the_value_function(rates: list[list[float]], k: float) -> None:
    base = solve_leg(leg([300, 120], rates, 4))
    assert (np.diff(base.value, axis=1) >= -1e-9).all()  # more seats never hurt
    assert (np.diff(base.value, n=2, axis=1) <= 1e-9).all()  # seats have decreasing worth
    assert (np.diff(base.bid_price[:, 1:], axis=0) <= 1e-9).all()  # a seat loses value over time
    scaled = solve_leg(leg([300 * k, 120 * k], rates, 4))
    np.testing.assert_allclose(scaled.value, k * base.value, atol=1e-8)


def test_zero_fare_class_changes_nothing() -> None:
    with_free = solve_leg(leg([100, 0], [[0.3, 0.4]] * 5, 2))
    without = solve_leg(leg([100], [[0.3]] * 5, 2))
    np.testing.assert_allclose(with_free.value, without.value)
