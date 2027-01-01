import numpy as np

from airline_rm.bounds.single_leg import hindsight_revenue
from airline_rm.control.dp_policy import DPPolicy
from airline_rm.control.fcfs import FCFS
from airline_rm.demand.reference import s1_single_leg
from airline_rm.sim.engine import simulate


def test_no_policy_beats_hindsight_on_any_single_path() -> None:
    scenario = s1_single_leg(1.2)
    bound = hindsight_revenue(scenario, n_departures=100, seed=3)
    for policy in (FCFS(), DPPolicy(scenario)):
        revenue = simulate(scenario, {"p": policy}, n_departures=100, seed=3).revenue
        assert (revenue <= bound + 1e-9).all()


def test_exact_value_lies_below_expected_hindsight() -> None:
    scenario = s1_single_leg(1.2)
    bound = hindsight_revenue(scenario, n_departures=400, seed=4)
    error = bound.std(ddof=1) / np.sqrt(bound.size)
    assert DPPolicy(scenario).solution.expected_revenue <= bound.mean() + 3 * error
