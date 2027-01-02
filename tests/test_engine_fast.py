import numpy as np
import pytest

from airline_rm.api.errors import ScenarioError
from airline_rm.control.dp_policy import DPPolicy
from airline_rm.control.emsr_policy import EMSRaPolicy, EMSRbPolicy
from airline_rm.control.fcfs import FCFS
from airline_rm.demand.reference import s1_single_leg, s3_two_legs
from airline_rm.sim.engine import simulate
from airline_rm.sim.engine_fast import simulate_thresholds


@pytest.mark.parametrize("factor", [0.5, 1.2])
def test_every_departure_matches_the_reference_engine(factor: float) -> None:
    scenario = s1_single_leg(factor)
    believed = scenario.with_demand(0.8)
    for policy in (
        FCFS(),
        EMSRaPolicy(scenario, 20),
        EMSRbPolicy(scenario, 1),
        EMSRbPolicy(scenario, 20, forecast=believed),
        DPPolicy(scenario),
        DPPolicy(scenario, forecast=believed),
    ):
        slow = simulate(scenario, {"p": policy}, n_departures=40, seed=13)
        fast = simulate_thresholds(scenario, "p", policy, n_departures=40, seed=13)
        np.testing.assert_array_equal(fast.revenue, slow.revenue)
        np.testing.assert_array_equal(fast.seats_sold, slow.seats_sold)


def test_networks_need_the_reference_engine() -> None:
    with pytest.raises(ScenarioError, match="one leg"):
        simulate_thresholds(s3_two_legs(), "p", FCFS(), n_departures=1, seed=1)
