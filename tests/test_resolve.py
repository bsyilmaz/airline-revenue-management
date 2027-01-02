import numpy as np
import pytest

from airline_rm.api.scenario import Scenario
from airline_rm.api.tables import BidPriceTable
from airline_rm.control.cost_policy import CostPolicy
from airline_rm.control.dlp import solve_dlp
from airline_rm.control.network_dp import solve_network
from airline_rm.control.resolve import AllocationPolicy, ResolvedBidPricePolicy
from airline_rm.demand.reference import s3_two_legs
from airline_rm.sim.engine import simulate


def mean(scenario: Scenario, policy: object, n: int = 400) -> float:
    run = simulate(scenario, {"p": policy}, n_departures=n, seed=4)  # type: ignore[dict-item]
    return float(run.revenue.mean())


def test_one_update_equals_fixed_bid_prices() -> None:
    scenario = s3_two_legs(1.2)
    fixed = CostPolicy(BidPriceTable.constant(scenario, solve_dlp(scenario).duals))
    once = ResolvedBidPricePolicy(scenario, 1)
    a, b = (simulate(scenario, {"p": p}, n_departures=30, seed=1).revenue for p in (fixed, once))
    np.testing.assert_array_equal(a, b)


def test_resolving_repairs_the_tie_that_hurts_fixed_prices() -> None:
    scenario = s3_two_legs(1.2)
    fixed = mean(scenario, ResolvedBidPricePolicy(scenario, 1))
    resolved = mean(scenario, ResolvedBidPricePolicy(scenario, 40))
    optimum = float(solve_network(scenario)[0, -1, -1])
    assert fixed < resolved < 1.03 * optimum


def test_allocation_sells_about_the_planned_quantities() -> None:
    scenario = s3_two_legs(1.2)
    plan = solve_dlp(scenario).sales
    run = simulate(
        scenario, {"p": AllocationPolicy(scenario)}, n_departures=800, seed=2, keep_events=True
    )
    sold = np.array(
        [
            sum(e.product_id == p.product_id for log in run.events for e in log) / 800
            for p in scenario.products
        ]
    )
    assert (sold <= plan + 0.25).all()  # flights that fill up can only sell less
    assert sold.sum() > 0.8 * plan.sum()


@pytest.mark.parametrize("updates", [0, 201])
def test_update_count_is_validated(updates: int) -> None:
    with pytest.raises(ValueError, match="updates"):
        ResolvedBidPricePolicy(s3_two_legs(), updates)
