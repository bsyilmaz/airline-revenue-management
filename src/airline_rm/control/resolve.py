"""Network control that solves the linear program again as seats sell."""

import numpy as np

from airline_rm.api.errors import ScenarioMismatchError
from airline_rm.api.scenario import Scenario
from airline_rm.api.types import Event, InventoryView, Offer, ShoppingRequest
from airline_rm.control.dlp import DLPSolution, solve_dlp
from airline_rm.control.fcfs import filed_offers, fits


class _Resolver:
    """Linear programs at equally spaced periods, remembered per remaining inventory."""

    def __init__(self, scenario: Scenario, updates: int) -> None:
        if not 1 <= updates <= scenario.periods:
            raise ValueError("updates must be between 1 and the number of periods")
        self._scenario = scenario
        self._starts = np.linspace(0, scenario.periods, updates, endpoint=False).astype(np.int64)
        self._known: dict[tuple[int, ...], DLPSolution] = {}
        self._stage = -1

    def reset(self, scenario: Scenario) -> None:
        if scenario.scenario_hash != self._scenario.scenario_hash:
            raise ScenarioMismatchError("the policy was built for a different scenario")
        self._stage = -1

    def current(self, inv: InventoryView) -> tuple[DLPSolution, int]:
        """Solution in force and the period it was solved for."""
        stage = int(np.searchsorted(self._starts, inv.t, side="right")) - 1
        if stage != self._stage:
            seats = tuple(inv.remaining[r] for r in self._scenario.capacity)
            key = (stage, *seats)
            if key not in self._known:
                demand = self._scenario.remaining_demand[self._starts[stage]]
                self._known[key] = solve_dlp(self._scenario, demand, capacity=inv.remaining)
            self._active, self._stage = self._known[key], stage
        return self._active, int(self._starts[self._stage])


class ResolvedBidPricePolicy:
    """Accept when the fare covers the current seat values.

    Inventory changes between two requests, so a solution is computed at the first request
    after its planned period.
    """

    def __init__(self, scenario: Scenario, updates: int) -> None:
        self._resolver = _Resolver(scenario, updates)

    def reset(self, scenario: Scenario, rng: np.random.Generator) -> None:
        self._resolver.reset(scenario)
        self._offers = filed_offers(scenario)

    def offer(self, req: ShoppingRequest, inv: InventoryView) -> tuple[Offer, ...]:
        duals = self._resolver.current(inv)[0].duals
        return tuple(
            o
            for o in self._offers
            if fits(o, inv) and o.price >= sum(duals[r] * u for r, u in o.resource_use.items())
        )

    def observe(self, event: Event) -> None:
        return None


class AllocationPolicy:
    """Accept each product with the probability that meets its planned sales.

    A price rule takes all or none of a product. This one can take a part of it, which is what
    the linear program asks for when a seat value equals a fare.
    """

    def __init__(self, scenario: Scenario, updates: int = 1) -> None:
        self._resolver = _Resolver(scenario, updates)
        self._demand = scenario.remaining_demand

    def reset(self, scenario: Scenario, rng: np.random.Generator) -> None:
        self._resolver.reset(scenario)
        self._offers = filed_offers(scenario)
        self._rng = rng

    def offer(self, req: ShoppingRequest, inv: InventoryView) -> tuple[Offer, ...]:
        solution, start = self._resolver.current(inv)
        draws = self._rng.random(len(self._offers))
        expected = self._demand[start]
        return tuple(
            o
            for o, u, sales, demand in zip(
                self._offers, draws, solution.sales, expected, strict=True
            )
            if u * demand < sales and fits(o, inv)
        )

    def observe(self, event: Event) -> None:
        return None
