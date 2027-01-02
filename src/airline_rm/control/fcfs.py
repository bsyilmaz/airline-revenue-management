"""First come, first served: sell everything until the flight is full."""

import numpy as np

from airline_rm.api.scenario import Scenario
from airline_rm.api.types import Event, InventoryView, Offer, ShoppingRequest
from airline_rm.demand.latent import IntArray


def filed_offers(scenario: Scenario) -> tuple[Offer, ...]:
    """One offer per product at its filed fare."""
    return tuple(
        Offer(p.product_id, p.product_id, p.fare, p.resource_use) for p in scenario.products
    )


def fits(offer: Offer, inv: InventoryView) -> bool:
    return all(inv.remaining[r] >= units for r, units in offer.resource_use.items())


class FCFS:
    """Baseline without any control."""

    @staticmethod
    def seats_needed(scenario: Scenario) -> IntArray:
        """A request is accepted whenever one seat is left."""
        return np.ones((scenario.periods, len(scenario.products)), dtype=np.int64)

    def reset(self, scenario: Scenario, rng: np.random.Generator) -> None:
        self._offers = filed_offers(scenario)

    def offer(self, req: ShoppingRequest, inv: InventoryView) -> tuple[Offer, ...]:
        return tuple(o for o in self._offers if fits(o, inv))

    def observe(self, event: Event) -> None:
        return None
