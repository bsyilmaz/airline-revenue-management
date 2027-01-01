"""Accept a request when its fare covers the opportunity cost of its seats."""

import numpy as np

from airline_rm.api.protocols import OpportunityCostProvider
from airline_rm.api.scenario import Scenario
from airline_rm.api.types import Event, InventoryView, Offer, ShoppingRequest
from airline_rm.control.fcfs import filed_offers


class CostPolicy:
    """Works with any source of opportunity costs, including other packages."""

    def __init__(self, provider: OpportunityCostProvider) -> None:
        self._provider = provider

    def reset(self, scenario: Scenario, rng: np.random.Generator) -> None:
        self._offers = filed_offers(scenario)

    def offer(self, req: ShoppingRequest, inv: InventoryView) -> tuple[Offer, ...]:
        return tuple(
            o
            for o in self._offers
            if o.price >= self._provider.cost(inv.t, inv.remaining, o.resource_use)
        )

    def observe(self, event: Event) -> None:
        return None
