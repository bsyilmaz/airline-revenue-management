from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from airline_rm.api.errors import PolicyError, ScenarioError
from airline_rm.api.types import EventKind
from airline_rm.bounds.single_leg import hindsight_revenue
from airline_rm.control.fcfs import FCFS
from airline_rm.demand.reference import s1_single_leg, s3_two_legs
from airline_rm.sim.engine import simulate
from airline_rm.sim.engine_fast import simulate_thresholds

BASE = s1_single_leg(1.5)
SCENARIO = replace(BASE, cancel_hazard=0.0001, show_rate=0.9, refund_share=0.5, denied_cost=800.0)


def test_every_booking_ends_exactly_once_and_the_money_adds_up() -> None:
    run = simulate(
        SCENARIO, {"p": FCFS()}, n_departures=30, seed=3, authorised={"LEG": 115}, keep_events=True
    )
    assert run.denied is not None
    for d, log in enumerate(run.events):
        kinds = Counter(e.kind for e in log)
        booked = {e.uid for e in log if e.kind is EventKind.BOOKED}
        ended = [
            e.uid
            for e in log
            if e.kind in (EventKind.CANCELLED, EventKind.NO_SHOW, EventKind.DENIED_BOARDING)
        ]
        assert len(ended) == len(set(ended))
        assert set(ended) <= booked
        assert run.seats_sold[d] == len(booked) - len(ended)
        assert run.denied[d] == kinds[EventKind.DENIED_BOARDING]
        assert run.revenue[d] == pytest.approx(sum(e.amount for e in log))
    assert run.seats_sold.max() <= 100
    assert run.denied.sum() > 0


def test_cancelled_seats_are_sold_again() -> None:
    run = simulate(
        replace(SCENARIO, show_rate=1.0), {"p": FCFS()}, n_departures=10, seed=1, keep_events=True
    )
    bookings = [sum(e.kind is EventKind.BOOKED for e in log) for log in run.events]
    assert max(bookings) > 100


def test_without_attrition_an_authorised_level_at_capacity_changes_nothing() -> None:
    plain = simulate(BASE, {"p": FCFS()}, n_departures=10, seed=2)
    same = simulate(BASE, {"p": FCFS()}, n_departures=10, seed=2, authorised={"LEG": 100})
    np.testing.assert_array_equal(plain.revenue, same.revenue)
    assert same.denied is not None
    assert same.denied.sum() == 0


def test_tools_that_ignore_attrition_refuse_it() -> None:
    with pytest.raises(ScenarioError):
        simulate_thresholds(SCENARIO, "p", FCFS(), n_departures=1, seed=1)
    with pytest.raises(ScenarioError):
        hindsight_revenue(SCENARIO, n_departures=1, seed=1)
    with pytest.raises(PolicyError, match="one leg"):
        simulate(s3_two_legs(), {"p": FCFS()}, n_departures=1, seed=1, authorised={"A": 1, "B": 1})
