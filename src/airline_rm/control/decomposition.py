"""Split a network into single legs and bound the optimum from above."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from airline_rm.api.errors import ScenarioError
from airline_rm.api.scenario import Scenario
from airline_rm.api.tables import BidPriceTable


@dataclass(frozen=True)
class Decomposition:
    table: BidPriceTable
    bounds: dict[str, float]

    @property
    def upper_bound(self) -> float:
        """Every leg gives a valid bound, so the smallest one counts."""
        return min(self.bounds.values())


def decompose(scenario: Scenario, prices: Mapping[str, float]) -> Decomposition:
    """Solve one dynamic program per leg with the other legs priced at ``prices``.

    Any non-negative prices relax the other capacity constraints, so each leg yields a valid
    upper bound. Products that do not use the leg stay in its program: dropping them would
    break the bound.
    """
    if any(prices[r] < 0 for r in scenario.capacity):
        raise ScenarioError("prices must be non-negative")
    if any(u != 1 for p in scenario.products for u in p.resource_use.values()):
        raise ScenarioError("decomposition supports one seat per leg and product")
    tables, bounds = {}, {}
    for leg, seats in scenario.capacity.items():
        others = {r: v for r, v in prices.items() if r != leg}
        net = np.array(
            [
                p.fare - sum(others.get(r, 0.0) * u for r, u in p.resource_use.items())
                for p in scenario.products
            ]
        )
        uses = np.array([leg in p.resource_use for p in scenario.products])
        free_gain = scenario.rates[:, ~uses] @ np.maximum(net[~uses], 0.0)
        value = np.zeros(seats + 1)
        table = np.full((scenario.periods, seats + 1), np.inf)
        for t in range(scenario.periods - 1, -1, -1):
            table[t, 1:] = np.diff(value)
            gain = np.maximum(net[uses][:, None] - table[t, 1:], 0.0)
            value = value + free_gain[t]
            value[1:] += scenario.rates[t, uses] @ gain
        tables[leg] = table
        bounds[leg] = float(value[-1]) + sum(
            others[r] * c for r, c in scenario.capacity.items() if r != leg
        )
    return Decomposition(BidPriceTable(tables, scenario.scenario_hash), bounds)
