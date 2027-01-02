from collections import Counter

import numpy as np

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
