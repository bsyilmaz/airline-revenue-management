import numpy as np
import pytest

from airline_rm.api.errors import ScenarioMismatchError
from airline_rm.control.dp_policy import DPPolicy
from airline_rm.demand.reference import s1_single_leg
from airline_rm.sim.engine import simulate


@pytest.mark.parametrize("factor", [0.8, 1.2, 1.5])
def test_simulated_mean_matches_the_exact_value(factor: float) -> None:
    """The simulator and the dynamic program must describe the same process."""
    scenario = s1_single_leg(factor)
    policy = DPPolicy(scenario)
    revenue = simulate(scenario, {"dp": policy}, n_departures=400, seed=5).revenue
    standard_error = revenue.std(ddof=1) / np.sqrt(revenue.size)
    assert abs(revenue.mean() - policy.solution.expected_revenue) < 4 * standard_error


def test_table_cannot_be_used_on_another_scenario() -> None:
    with pytest.raises(ScenarioMismatchError):
        simulate(s1_single_leg(1.0), {"dp": DPPolicy(s1_single_leg(1.2))}, n_departures=1, seed=1)


def test_a_wrong_forecast_costs_revenue() -> None:
    scenario = s1_single_leg(1.2)
    right, wrong = (
        simulate(scenario, {"dp": p}, n_departures=200, seed=6).revenue.mean()
        for p in (DPPolicy(scenario), DPPolicy(scenario, scenario.with_demand(0.5)))
    )
    assert wrong < right
