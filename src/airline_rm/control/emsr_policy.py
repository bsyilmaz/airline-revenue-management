"""EMSR heuristics as seat inventory policies."""

from collections.abc import Callable, Sequence

import numpy as np

from airline_rm.api.errors import ScenarioError
from airline_rm.api.scenario import Scenario
from airline_rm.api.types import Event, InventoryView, Offer, ShoppingRequest
from airline_rm.control.emsr import emsr_a_protection, emsr_b_protection
from airline_rm.control.fcfs import filed_offers
from airline_rm.demand.latent import IntArray

Protection = Callable[[Sequence[float], Sequence[float]], tuple[int, ...]]


class EMSRbPolicy:
    """Nested control with protection levels recomputed at data-collection points.

    ``updates`` is the number of equally spaced points, the first one at the start of sales.
    Without ``forecast`` the policy knows the true mean demand, which isolates the control rule
    from forecast error.
    """

    protection: Protection = staticmethod(emsr_b_protection)

    def __init__(
        self, scenario: Scenario, updates: int = 1, forecast: Scenario | None = None
    ) -> None:
        believed = (forecast or scenario).remaining_demand
        if len(scenario.capacity) != 1:
            raise ScenarioError("EMSR controls exactly one leg")
        if not 1 <= updates <= scenario.periods:
            raise ValueError("updates must be between 1 and the number of periods")
        order = sorted(range(len(scenario.products)), key=lambda j: -scenario.products[j].fare)
        fares = [scenario.products[j].fare for j in order]
        self._leg = next(iter(scenario.capacity))
        self._starts = np.linspace(0, scenario.periods, updates, endpoint=False).astype(np.int64)
        self._levels: list[Sequence[int]] = [
            (0, *self.protection(fares, [float(believed[t, j]) for j in order]))
            for t in self._starts
        ]
        offers = filed_offers(scenario)
        self._offers = tuple(offers[j] for j in order)
        self._order = order
        self._hash = scenario.scenario_hash

    def seats_needed(self, scenario: Scenario) -> IntArray:
        """Smallest seat count at which each product is offered, per period."""
        stage = np.searchsorted(self._starts, np.arange(scenario.periods), side="right") - 1
        by_fare = np.array(self._levels, dtype=np.int64)[stage] + 1
        needed = np.empty_like(by_fare)
        needed[:, self._order] = by_fare
        return needed

    def reset(self, scenario: Scenario, rng: np.random.Generator) -> None:
        if scenario.scenario_hash != self._hash:
            raise ScenarioError("the policy was built for a different scenario")

    def offer(self, req: ShoppingRequest, inv: InventoryView) -> tuple[Offer, ...]:
        levels = self._levels[int(np.searchsorted(self._starts, inv.t, side="right")) - 1]
        seats = inv.remaining[self._leg]
        return tuple(o for o, y in zip(self._offers, levels, strict=True) if seats > y)

    def observe(self, event: Event) -> None:
        return None


class EMSRaPolicy(EMSRbPolicy):
    """Same control with EMSR-a protection levels."""

    protection: Protection = staticmethod(emsr_a_protection)
