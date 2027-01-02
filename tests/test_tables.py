from pathlib import Path

import numpy as np
import pytest

from airline_rm.api.errors import ScenarioMismatchError
from airline_rm.api.protocols import OpportunityCostProvider
from airline_rm.api.tables import BidPriceTable
from airline_rm.control.cost_policy import CostPolicy
from airline_rm.control.dp_leg import solve_leg
from airline_rm.control.dp_policy import DPPolicy
from airline_rm.demand.reference import s1_single_leg
from airline_rm.sim.engine import simulate

INF = float("inf")


def test_cost_adds_seats_and_is_infinite_exactly_when_it_cannot_fit() -> None:
    table = BidPriceTable({"A": np.array([[INF, 30.0, 20.0]]), "B": np.array([[INF, 5.0]])}, "hash")
    assert isinstance(table, OpportunityCostProvider)
    assert table.cost(0, {"A": 2, "B": 1}, {"A": 1, "B": 1}) == 25
    assert table.cost(0, {"A": 2, "B": 1}, {"A": 2}) == 50
    assert table.cost(0, {"A": 2, "B": 0}, {"A": 1, "B": 1}) == INF
    assert table.cost(0, {"A": 1, "B": 1}, {"A": 2}) == INF


def test_table_without_a_full_flight_column_is_refused() -> None:
    with pytest.raises(ValueError, match="infinite cost"):
        BidPriceTable({"A": np.array([[1.0, 2.0]])}, "hash")


def test_generic_policy_reproduces_the_dedicated_one() -> None:
    scenario = s1_single_leg(1.2)
    table = BidPriceTable({"LEG": solve_leg(scenario).bid_price}, scenario.scenario_hash)
    a = simulate(scenario, {"p": CostPolicy(table)}, n_departures=20, seed=8)
    b = simulate(scenario, {"p": DPPolicy(scenario)}, n_departures=20, seed=8)
    np.testing.assert_array_equal(a.revenue, b.revenue)


def test_saved_table_returns_unchanged_and_only_for_its_scenario(tmp_path: Path) -> None:
    scenario = s1_single_leg(1.2, periods=500)
    table = BidPriceTable({"LEG": solve_leg(scenario).bid_price}, scenario.scenario_hash)
    path = tmp_path / "table.npz"
    table.save(path, method="leg-dp")
    np.testing.assert_array_equal(
        BidPriceTable.load(path, scenario).prices["LEG"], table.prices["LEG"]
    )
    other = scenario.with_demand(0.9)
    with pytest.raises(ScenarioMismatchError):
        BidPriceTable.load(path, other)
    assert BidPriceTable.load(path, other, allow_mismatch=True).scenario_hash == table.scenario_hash
