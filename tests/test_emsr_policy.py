import pytest

from airline_rm.api.types import InventoryView, MarketContext, ShoppingRequest
from airline_rm.control.dp_policy import DPPolicy
from airline_rm.control.emsr_policy import EMSRaPolicy, EMSRbPolicy
from airline_rm.control.fcfs import FCFS
from airline_rm.demand.reference import s1_single_leg
from airline_rm.sim.engine import simulate

REQUEST = ShoppingRequest(0, 0, MarketContext("AAA-BBB", 360.0))


def test_open_classes_are_nested_by_fare() -> None:
    policy = EMSRbPolicy(s1_single_leg(0.8), updates=5)
    previous = 0
    for seats in range(101):
        offers = policy.offer(REQUEST, InventoryView(0, {"LEG": seats}, {}))
        assert [o.product_id for o in offers] == ["F1", "F2", "F3", "F4"][: len(offers)]
        assert len(offers) >= previous
        previous = len(offers)
    assert previous == 4


def test_cheapest_class_stays_closed_when_better_demand_fills_the_flight() -> None:
    # At factor 1.2 the three higher classes alone expect 114 requests for 100 seats.
    policy = EMSRbPolicy(s1_single_leg(1.2))
    offers = policy.offer(REQUEST, InventoryView(0, {"LEG": 100}, {}))
    assert [o.product_id for o in offers] == ["F1", "F2", "F3"]


def test_orders_between_no_control_and_the_optimum() -> None:
    scenario = s1_single_leg(1.5)
    dp = DPPolicy(scenario)
    revenue = {
        name: simulate(scenario, {name: p}, n_departures=300, seed=2).revenue.mean()
        for name, p in {"fcfs": FCFS(), "emsr": EMSRbPolicy(scenario, 20), "dp": dp}.items()
    }
    assert revenue["fcfs"] < revenue["emsr"] <= revenue["dp"] * 1.005


@pytest.mark.parametrize("updates", [0, 2001])
def test_update_count_is_validated(updates: int) -> None:
    with pytest.raises(ValueError, match="updates"):
        EMSRbPolicy(s1_single_leg(), updates)


def test_emsr_a_policy_uses_its_own_levels() -> None:
    scenario = s1_single_leg(1.0)
    a, b = (
        simulate(scenario, {"p": kind(scenario, 5)}, n_departures=40, seed=9).revenue
        for kind in (EMSRaPolicy, EMSRbPolicy)
    )
    assert (a != b).any()
