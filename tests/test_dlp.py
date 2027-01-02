import numpy as np
import pytest

from airline_rm.api.scenario import Product, Scenario
from airline_rm.control.dlp import solve_dlp
from airline_rm.demand.reference import s1_single_leg, s3_two_legs


def test_hand_computed_case() -> None:
    # 10 seats: 4 high-fare requests, the rest low fare. One more seat earns a low fare.
    products = (Product("H", 200, {"L": 1}), Product("X", 100, {"L": 1}))
    solution = solve_dlp(Scenario("h", {"L": 10}, products, np.tile([0.04, 0.2], (100, 1))))
    assert solution.value == pytest.approx(4 * 200 + 6 * 100)
    assert solution.duals == pytest.approx({"L": 100})


def test_slack_capacity_has_no_value() -> None:
    assert solve_dlp(s1_single_leg(0.5)).duals == {"LEG": 0.0}


def test_strong_duality() -> None:
    scenario = s3_two_legs(1.3)
    solution = solve_dlp(scenario)
    capacity_part = sum(solution.duals[r] * c for r, c in scenario.capacity.items())
    surplus = [
        max(p.fare - sum(solution.duals[r] * u for r, u in p.resource_use.items()), 0)
        for p in scenario.products
    ]
    dual_value = capacity_part + float(np.dot(surplus, scenario.remaining_demand[0]))
    assert dual_value == pytest.approx(solution.value)


def test_integer_version_never_beats_the_relaxation() -> None:
    scenario = s3_two_legs()
    demand = np.array([3.0, 5.0, 2.0, 7.0, 4.0, 6.0])
    whole = solve_dlp(scenario, demand, integer=True)
    np.testing.assert_allclose(whole.sales, np.round(whole.sales), atol=1e-6)
    assert whole.value <= solve_dlp(scenario, demand).value + 1e-9


def test_remaining_capacity_replaces_the_full_one() -> None:
    scenario = s3_two_legs()
    empty = solve_dlp(scenario, capacity={"A": 0, "B": 0})
    assert empty.value == 0
    half = solve_dlp(scenario, capacity={"A": 5, "B": 5})
    assert half.value < solve_dlp(scenario).value
