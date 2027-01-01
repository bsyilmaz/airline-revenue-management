"""Exact dynamic program for one flight leg."""

from dataclasses import dataclass

import numpy as np

from airline_rm.api.errors import ScenarioError
from airline_rm.api.scenario import FloatArray, Scenario


@dataclass(frozen=True)
class LegSolution:
    """``value`` has shape ``[T+1, C+1]``, ``bid_price`` has shape ``[T, C+1]`` (ADR-001)."""

    value: FloatArray
    bid_price: FloatArray

    @property
    def expected_revenue(self) -> float:
        return float(self.value[0, -1])


def solve_leg(scenario: Scenario) -> LegSolution:
    """Backward induction. Exact for the one-event-per-period request process of ADR-002."""
    if len(scenario.capacity) != 1:
        raise ScenarioError("solve_leg needs a scenario with exactly one resource")
    if any(units != 1 for p in scenario.products for units in p.resource_use.values()):
        raise ScenarioError("solve_leg supports products that use one seat")
    seats = next(iter(scenario.capacity.values()))
    fares = np.array([p.fare for p in scenario.products])
    value = np.zeros((scenario.periods + 1, seats + 1))
    bid = np.full((scenario.periods, seats + 1), np.inf)
    for t in range(scenario.periods - 1, -1, -1):
        bid[t, 1:] = np.diff(value[t + 1])
        gain = np.maximum(fares[:, None] - bid[t, 1:], 0.0)
        value[t, 1:] = value[t + 1, 1:] + scenario.rates[t] @ gain
    return LegSolution(value, bid)
