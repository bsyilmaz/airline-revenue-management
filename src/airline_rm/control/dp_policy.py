"""Control a flight with the exact bid-price table."""

import numpy as np

from airline_rm.api.errors import ScenarioMismatchError
from airline_rm.api.scenario import Scenario
from airline_rm.api.types import Event, InventoryView, Offer, ShoppingRequest
from airline_rm.control.dp_leg import LegSolution, solve_leg
from airline_rm.control.fcfs import filed_offers


class DPPolicy:
    """Offer every product whose fare covers the value of the seat it takes.

    With ``forecast`` the table is solved for believed demand while real demand may differ.
    """

    def __init__(self, scenario: Scenario, forecast: Scenario | None = None) -> None:
        self.solution: LegSolution = solve_leg(forecast or scenario)
        self._hash = scenario.scenario_hash
        self._leg = next(iter(scenario.capacity))

    def reset(self, scenario: Scenario, rng: np.random.Generator) -> None:
        if scenario.scenario_hash != self._hash:
            raise ScenarioMismatchError("the table was solved for a different scenario")
        self._offers = filed_offers(scenario)

    def offer(self, req: ShoppingRequest, inv: InventoryView) -> tuple[Offer, ...]:
        # bid_price is +inf with no seats left, so a full flight offers nothing.
        cost = self.solution.bid_price[inv.t, inv.remaining[self._leg]]
        return tuple(o for o in self._offers if o.price >= cost)

    def observe(self, event: Event) -> None:
        return None
