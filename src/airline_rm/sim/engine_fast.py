"""Fast simulator for one leg and policies that are seat thresholds.

The reference engine calls a policy object for every request. Most single-leg policies are
fully described by the number of seats that must be left to accept a product, and then a
departure is one short loop over integers.
"""

from typing import Protocol

import numpy as np

from airline_rm.api.errors import ScenarioError
from airline_rm.api.scenario import Scenario
from airline_rm.demand.latent import IntArray, departure_rng, draw_arrivals
from airline_rm.sim.engine import DEMAND_STREAM, SimResult


class ThresholdPolicy(Protocol):
    def seats_needed(self, scenario: Scenario) -> IntArray: ...


def simulate_thresholds(
    scenario: Scenario, seller: str, policy: ThresholdPolicy, *, n_departures: int, seed: int
) -> SimResult:
    """Same customers, decisions and revenue as ``simulate``, without an event log."""
    if len(scenario.capacity) != 1 or any(
        u != 1 for p in scenario.products for u in p.resource_use.values()
    ):
        raise ScenarioError("the fast engine needs one leg and one-seat products")
    if scenario.has_attrition:
        raise ScenarioError("the fast engine does not know cancellations or no-shows")
    if n_departures < 1:
        raise ValueError("n_departures must be at least 1")
    capacity = next(iter(scenario.capacity.values()))
    needed = policy.seats_needed(scenario).tolist()
    fares = [p.fare for p in scenario.products]
    revenue = np.zeros(n_departures)
    sold = np.zeros(n_departures)
    for d in range(n_departures):
        periods, products = draw_arrivals(scenario, departure_rng(seed, d, DEMAND_STREAM))
        seats, total = capacity, 0.0
        for t, j in zip(periods.tolist(), products.tolist(), strict=True):
            if seats >= needed[t][j]:
                seats -= 1
                total += fares[j]
        revenue[d] = total
        sold[d] = capacity - seats
    return SimResult(seller, scenario.scenario_hash, seed, revenue, sold, capacity)
