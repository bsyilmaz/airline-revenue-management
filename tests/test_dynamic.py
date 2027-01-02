from dataclasses import replace

import numpy as np
import pytest

from airline_rm.api.errors import ScenarioError
from airline_rm.bench_overbook import scenario_s5
from airline_rm.control.dp_leg import solve_leg
from airline_rm.demand.reference import s1_single_leg
from airline_rm.overbook.dynamic import DynamicOverbookPolicy, solve_overbooking
from airline_rm.sim.engine import simulate


def test_without_attrition_it_is_the_plain_dynamic_program() -> None:
    scenario = replace(s1_single_leg(1.2, capacity=30, periods=800), denied_cost=1e6)
    plain = solve_leg(scenario).value
    value = solve_overbooking(scenario, 30).value
    np.testing.assert_allclose(value, plain[:, ::-1])
    # Room to overbook is worthless when everyone shows up and denial is expensive.
    np.testing.assert_allclose(solve_overbooking(scenario, 40).value[0, 0], plain[0, 30])


def test_terminal_cost_is_the_expected_compensation() -> None:
    scenario = scenario_s5()
    shows = np.random.default_rng(1).binomial(112, scenario.show_rate, 400_000)
    simulated = -scenario.denied_cost * np.maximum(shows - 100, 0).mean()
    assert solve_overbooking(scenario, 120).value[-1, 112] == pytest.approx(simulated, rel=0.02)


def test_simulation_agrees_with_the_computed_profit() -> None:
    scenario = scenario_s5()
    policy = DynamicOverbookPolicy(scenario, 130)
    run = simulate(
        scenario, {"p": policy}, n_departures=400, seed=3, authorised={"LEG": 130}
    ).revenue
    error = run.std(ddof=1) / np.sqrt(run.size)
    expected = policy.solution.value[0, 0]
    assert abs(run.mean() - expected) < 4 * error + 0.002 * expected


def test_bad_sizes_are_refused() -> None:
    with pytest.raises(ScenarioError, match="at least"):
        solve_overbooking(scenario_s5(), 99)
    with pytest.raises(ScenarioError, match="events per period"):
        solve_overbooking(replace(scenario_s5(), cancel_hazard=0.01), 130)
