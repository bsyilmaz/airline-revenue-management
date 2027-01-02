from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from airline_rm.demand.latent import departure_rng, draw_arrivals, draw_requests
from airline_rm.demand.reference import s1_single_leg


def test_counts_match_expected_demand_within_four_standard_errors() -> None:
    scenario = s1_single_leg(1.2)
    n = 400
    counts: Counter[str] = Counter()
    for d in range(n):
        counts.update(r.product_id for r in draw_requests(scenario, departure_rng(7, d, 0)))
    mean = scenario.remaining_demand[0]
    variance = (scenario.rates * (1 - scenario.rates)).sum(axis=0)
    observed = np.array([counts[p.product_id] / n for p in scenario.products])
    assert (np.abs(observed - mean) < 4 * np.sqrt(variance / n)).all()


def test_at_most_one_request_per_period_in_time_order() -> None:
    times = [r.t for r in draw_requests(s1_single_leg(1.5), departure_rng(1, 0, 0))]
    assert times == sorted(set(times))


def test_streams_do_not_depend_on_call_order() -> None:
    scenario = s1_single_leg()
    alone = draw_requests(scenario, departure_rng(3, 5, 0))
    for d in range(5):
        draw_requests(scenario, departure_rng(3, d, 0))
    assert draw_requests(scenario, departure_rng(3, 5, 0)) == alone
    assert draw_requests(scenario, departure_rng(3, 6, 0)) != alone


def test_arrays_and_objects_describe_the_same_requests() -> None:
    scenario = s1_single_leg(1.2)
    periods, products = draw_arrivals(scenario, departure_rng(2, 0, 0))
    requests = draw_requests(scenario, departure_rng(2, 0, 0))
    assert [r.t for r in requests] == periods.tolist()
    assert [r.product_id for r in requests] == [scenario.products[j].product_id for j in products]


def test_attrition_rates_and_unchanged_arrivals() -> None:
    plain = s1_single_leg(1.2)
    scenario = replace(plain, cancel_hazard=0.0005, show_rate=0.9)
    drawn = [
        r
        for d in range(100)
        for r in draw_requests(scenario, departure_rng(4, d, 0), departure_rng(4, d, 2))
    ]
    untouched = [r for d in range(100) for r in draw_requests(plain, departure_rng(4, d, 0))]
    assert [(r.t, r.product_id) for r in drawn] == [(r.t, r.product_id) for r in untouched]
    survive = np.mean([(1 - 0.0005) ** (scenario.periods - 1 - r.t) for r in drawn])
    assert np.mean([r.cancel_at is None for r in drawn]) == pytest.approx(survive, abs=0.02)
    assert np.mean([r.shows for r in drawn]) == pytest.approx(0.9, abs=0.01)
    assert all(r.cancel_at is None or r.t < r.cancel_at < scenario.periods for r in drawn)


def test_attrition_needs_its_own_generator() -> None:
    with pytest.raises(ValueError, match="own generator"):
        draw_requests(replace(s1_single_leg(), show_rate=0.9), departure_rng(1, 0, 0))
