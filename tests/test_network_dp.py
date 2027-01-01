import numpy as np
import pytest

from airline_rm.api.errors import ScenarioError
from airline_rm.control.cost_policy import CostPolicy
from airline_rm.control.dp_leg import solve_leg
from airline_rm.control.network_dp import ExactNetworkCost, solve_network
from airline_rm.demand.reference import s1_single_leg, s3_two_legs
from airline_rm.sim.engine import simulate


def test_one_leg_network_equals_the_single_leg_program() -> None:
    scenario = s1_single_leg(1.2, capacity=20, periods=800)
    np.testing.assert_allclose(solve_network(scenario), solve_leg(scenario).value)


def test_simulation_agrees_with_the_exact_network_value() -> None:
    scenario = s3_two_legs(1.2)
    exact = ExactNetworkCost(scenario)
    revenue = simulate(scenario, {"p": CostPolicy(exact)}, n_departures=2000, seed=3).revenue
    error = revenue.std(ddof=1) / np.sqrt(revenue.size)
    assert abs(revenue.mean() - exact.expected_revenue) < 4 * error


def test_large_networks_are_refused() -> None:
    with pytest.raises(ScenarioError, match="too large"):
        solve_network(s1_single_leg(capacity=100_000))
