import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from airline_rm.api.scenario import Product, Scenario
from airline_rm.control.decomposition import decompose
from airline_rm.control.dlp import solve_dlp
from airline_rm.control.dp_leg import solve_leg
from airline_rm.control.network_dp import solve_network
from airline_rm.demand.latent import departure_rng, draw_requests
from airline_rm.demand.reference import s1_single_leg, s3_two_legs


def test_one_leg_decomposition_is_exact() -> None:
    scenario = s1_single_leg(1.2, capacity=30, periods=800)
    result = decompose(scenario, {"LEG": 0.0})
    exact = solve_leg(scenario)
    assert result.upper_bound == pytest.approx(exact.expected_revenue)
    np.testing.assert_allclose(result.table.prices["LEG"], exact.bid_price)


@st.composite
def small_networks(draw: st.DrawFn) -> Scenario:
    capacity = {"A": draw(st.integers(0, 3)), "B": draw(st.integers(0, 3))}
    uses = [{"A": 1}, {"B": 1}, {"A": 1, "B": 1}]
    products = tuple(Product(f"P{i}", draw(st.floats(1, 500)), use) for i, use in enumerate(uses))
    periods = draw(st.integers(1, 8))
    rates = [[draw(st.floats(0, 0.33)) for _ in uses] for _ in range(periods)]
    return Scenario("random", capacity, products, np.array(rates))


@settings(max_examples=150, deadline=None)
@given(small_networks(), st.floats(0, 300), st.floats(0, 300))
def test_bounds_are_ordered_on_random_networks(s: Scenario, a: float, b: float) -> None:
    exact = float(solve_network(s)[0, -1, -1])
    dlp = solve_dlp(s)
    tolerance = 1e-6 * (1 + dlp.value)
    assert exact <= decompose(s, {"A": a, "B": b}).upper_bound + tolerance  # any prices
    best = decompose(s, dlp.duals).upper_bound
    assert exact <= best + tolerance
    assert best <= dlp.value + tolerance


def test_exact_value_hindsight_and_dlp_are_ordered() -> None:
    scenario = s3_two_legs(1.2)
    ids = [p.product_id for p in scenario.products]
    values = []
    for d in range(300):
        wanted = np.zeros(len(ids))
        for request in draw_requests(scenario, departure_rng(1, d, 0)):
            wanted[ids.index(request.product_id)] += 1
        values.append(solve_dlp(scenario, wanted, integer=True).value)
    error = np.std(values, ddof=1) / np.sqrt(len(values))
    hindsight = float(np.mean(values))
    assert float(solve_network(scenario)[0, -1, -1]) <= hindsight + 3 * error
    assert hindsight <= solve_dlp(scenario).value + 3 * error
