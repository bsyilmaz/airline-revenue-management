"""Hindsight bound: the revenue of a seller who knows every future request."""

import numpy as np

from airline_rm.api.errors import ScenarioError
from airline_rm.api.scenario import FloatArray, Scenario
from airline_rm.demand.latent import departure_rng, draw_requests
from airline_rm.sim.engine import DEMAND_STREAM


def hindsight_revenue(scenario: Scenario, *, n_departures: int, seed: int) -> FloatArray:
    """Best achievable revenue per departure on the same demand paths as ``simulate``.

    On one leg with one-seat products this is the sum of the ``C`` highest requested fares.
    """
    if len(scenario.capacity) != 1 or any(
        u != 1 for p in scenario.products for u in p.resource_use.values()
    ):
        raise ScenarioError("this bound needs one leg and one-seat products")
    if scenario.has_attrition:
        raise ScenarioError("with cancellations a seat can be sold twice; this is no bound then")
    seats = next(iter(scenario.capacity.values()))
    fares = {p.product_id: p.fare for p in scenario.products}
    out = np.zeros(n_departures)
    for d in range(n_departures):
        requests = draw_requests(scenario, departure_rng(seed, d, DEMAND_STREAM))
        out[d] = sum(sorted((fares[r.product_id] for r in requests), reverse=True)[:seats])
    return out
