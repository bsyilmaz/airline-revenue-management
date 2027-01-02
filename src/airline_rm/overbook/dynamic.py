"""Accept or reject with cancellations, no-shows and denied boarding in mind."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import binom

from airline_rm.api.errors import ScenarioError, ScenarioMismatchError
from airline_rm.api.scenario import FloatArray, Scenario
from airline_rm.api.types import Event, InventoryView, Offer, ShoppingRequest
from airline_rm.control.fcfs import filed_offers


@dataclass(frozen=True)
class OverbookSolution:
    """``value[t, y]`` is the expected future profit with ``y`` bookings on hand."""

    value: FloatArray
    kept: FloatArray
    """``kept[t, j]`` is what a sale of product ``j`` in period ``t`` earns after refunds."""


def solve_overbooking(scenario: Scenario, max_bookings: int) -> OverbookSolution:
    """Backward induction over bookings on hand.

    Cancellation and show-up chances are equal for all bookings, so their number is all that
    matters. The program allows one event per period; the simulator can cancel several bookings
    at once, which is rare enough for the two to agree closely but not exactly.
    """
    if len(scenario.capacity) != 1 or any(
        u != 1 for p in scenario.products for u in p.resource_use.values()
    ):
        raise ScenarioError("dynamic overbooking needs one leg and one-seat products")
    seats = next(iter(scenario.capacity.values()))
    if max_bookings < seats:
        raise ScenarioError("max_bookings must be at least the number of seats")
    hazard = scenario.cancel_hazard
    busiest = float(scenario.rates.sum(axis=1).max()) + max_bookings * hazard
    if busiest > 1:
        raise ScenarioError("too many events per period; use more periods")
    periods = scenario.periods
    bookings = np.arange(max_bookings + 1)
    # E[(Bin(y, s) - C)+] grows by s * P(Bin(y, s) >= C) with each booking.
    growth = scenario.show_rate * binom.sf(seats - 1, bookings[:-1], scenario.show_rate)
    denied = np.concatenate([[0.0], np.cumsum(growth)])
    value = np.zeros((periods + 1, max_bookings + 1))
    value[periods] = -scenario.denied_cost * denied
    fares = np.array([p.fare for p in scenario.products])
    boards = scenario.show_rate * (1 - hazard) ** np.arange(periods - 1, -1, -1)
    kept = fares * (1 - scenario.refund_share * (1 - boards[:, None]))
    for t in range(periods - 1, -1, -1):
        after = value[t + 1]
        cost = after[:-1] - after[1:]
        gain = np.maximum(kept[t][:, None] - cost, 0.0)
        value[t] = after
        value[t, :-1] += scenario.rates[t] @ gain
        value[t, 1:] += bookings[1:] * hazard * cost
    return OverbookSolution(value, kept)


class DynamicOverbookPolicy:
    """Simulate with ``authorised`` equal to ``max_bookings``; the policy sets the real limit."""

    def __init__(self, scenario: Scenario, max_bookings: int) -> None:
        self.solution = solve_overbooking(scenario, max_bookings)
        self._leg = next(iter(scenario.capacity))
        self._max = max_bookings
        self._hash = scenario.scenario_hash

    def reset(self, scenario: Scenario, rng: np.random.Generator) -> None:
        if scenario.scenario_hash != self._hash:
            raise ScenarioMismatchError("the table was solved for a different scenario")
        self._offers = filed_offers(scenario)

    def offer(self, req: ShoppingRequest, inv: InventoryView) -> tuple[Offer, ...]:
        y = self._max - inv.remaining[self._leg]
        if y >= self._max:
            return ()
        after = self.solution.value[inv.t + 1]
        cost = after[y] - after[y + 1]
        kept = self.solution.kept[inv.t]
        return tuple(o for o, k in zip(self._offers, kept, strict=True) if k >= cost)

    def observe(self, event: Event) -> None:
        return None
