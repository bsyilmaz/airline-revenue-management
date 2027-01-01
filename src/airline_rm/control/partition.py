"""Fixed partition: every class owns its seats and never borrows unused ones."""

import numpy as np

from airline_rm.api.errors import ScenarioError
from airline_rm.api.scenario import Scenario
from airline_rm.api.types import Event, InventoryView, Offer, ShoppingRequest
from airline_rm.control.fcfs import filed_offers, fits


def expected_demand_partition(scenario: Scenario) -> dict[str, int]:
    """Give seats to classes in fare order until expected demand or capacity runs out."""
    if len(scenario.capacity) != 1:
        raise ScenarioError("a partition is defined for one leg")
    left = next(iter(scenario.capacity.values()))
    ids = [p.product_id for p in scenario.products]
    demand = dict(zip(ids, scenario.remaining_demand[0], strict=True))
    limits: dict[str, int] = {}
    for product in sorted(scenario.products, key=lambda p: -p.fare):
        limits[product.product_id] = min(left, round(float(demand[product.product_id])))
        left -= limits[product.product_id]
    return limits


class PartitionPolicy:
    """Shows what nesting is worth: each class is limited to its own seats."""

    def __init__(self, scenario: Scenario) -> None:
        self.limits = expected_demand_partition(scenario)

    def reset(self, scenario: Scenario, rng: np.random.Generator) -> None:
        self._offers = filed_offers(scenario)

    def offer(self, req: ShoppingRequest, inv: InventoryView) -> tuple[Offer, ...]:
        return tuple(
            o
            for o in self._offers
            if inv.bookings[o.product_id] < self.limits[o.product_id] and fits(o, inv)
        )

    def observe(self, event: Event) -> None:
        return None
