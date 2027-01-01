import numpy as np
import pytest

from airline_rm.api.errors import PolicyError
from airline_rm.api.types import EventKind, InventoryView, Offer, ShoppingRequest
from airline_rm.control.fcfs import FCFS
from airline_rm.demand.reference import s1_single_leg
from airline_rm.sim.engine import simulate


def test_same_seed_gives_an_identical_event_log() -> None:
    scenario = s1_single_leg(1.2)
    a = simulate(scenario, {"x": FCFS()}, n_departures=5, seed=11, keep_events=True)
    b = simulate(scenario, {"x": FCFS()}, n_departures=5, seed=11, keep_events=True)
    c = simulate(scenario, {"x": FCFS()}, n_departures=5, seed=12, keep_events=True)
    assert repr(a.events) == repr(b.events)
    assert repr(a.events) != repr(c.events)


def test_revenue_equals_the_sum_of_booking_events() -> None:
    result = simulate(s1_single_leg(1.5), {"x": FCFS()}, n_departures=5, seed=1, keep_events=True)
    totals = [sum(e.amount for e in log) for log in result.events]
    np.testing.assert_allclose(result.revenue, totals)


def test_fcfs_sells_out_under_excess_demand_and_never_oversells() -> None:
    result = simulate(s1_single_leg(1.5), {"x": FCFS()}, n_departures=20, seed=1)
    assert (result.seats_sold == 100).all()


def test_zero_capacity_sells_nothing() -> None:
    scenario = s1_single_leg(capacity=0)
    result = simulate(scenario, {"x": FCFS()}, n_departures=2, seed=1, keep_events=True)
    assert result.revenue.sum() == 0
    assert {e.kind for log in result.events for e in log} == {EventKind.NO_OFFER}


def test_policy_cannot_see_what_the_customer_wants() -> None:
    seen: list[ShoppingRequest] = []

    class Spy(FCFS):
        def offer(self, req: ShoppingRequest, inv: InventoryView) -> tuple[Offer, ...]:
            seen.append(req)
            return super().offer(req, inv)

    simulate(s1_single_leg(), {"x": Spy()}, n_departures=1, seed=1)
    assert seen
    assert not any(hasattr(r, "product_id") or hasattr(r, "latent") for r in seen)


def test_more_than_one_seller_is_refused_for_now() -> None:
    with pytest.raises(PolicyError):
        simulate(s1_single_leg(), {"a": FCFS(), "b": FCFS()}, n_departures=1, seed=1)
