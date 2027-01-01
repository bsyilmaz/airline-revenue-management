"""Exact dynamic program for small networks. Used as the truth for heuristics."""

from collections.abc import Mapping

import numpy as np

from airline_rm.api.errors import ScenarioError
from airline_rm.api.scenario import FloatArray, Scenario

MAX_CELLS = 20_000_000


def solve_network(scenario: Scenario) -> FloatArray:
    """Value function of shape ``[T+1, C_1+1, ..., C_m+1]``. Grows exponentially with legs."""
    resources = list(scenario.capacity)
    shape = tuple(scenario.capacity[r] + 1 for r in resources)
    if (scenario.periods + 1) * float(np.prod([float(n) for n in shape])) > MAX_CELLS:
        raise ScenarioError("network is too large for the exact dynamic program")
    value = np.zeros((scenario.periods + 1, *shape))
    for t in range(scenario.periods - 1, -1, -1):
        after = value[t + 1]
        value[t] = after
        for j, product in enumerate(scenario.products):
            use = [product.resource_use.get(r, 0) for r in resources]
            if any(u >= n for u, n in zip(use, shape, strict=True)):
                continue
            before_sale = tuple(slice(u, None) for u in use)
            after_sale = tuple(slice(None, n - u) for u, n in zip(use, shape, strict=True))
            gain = np.maximum(product.fare + after[after_sale] - after[before_sale], 0.0)
            value[t][before_sale] += scenario.rates[t, j] * gain
    return value


class ExactNetworkCost:
    """True opportunity cost of a trip, without the additive approximation."""

    def __init__(self, scenario: Scenario) -> None:
        self.value = solve_network(scenario)
        self._resources = list(scenario.capacity)

    @property
    def expected_revenue(self) -> float:
        return float(self.value[(0, *(-1 for _ in self._resources))])

    def cost(self, t: int, remaining: Mapping[str, int], resource_use: Mapping[str, int]) -> float:
        now = tuple(remaining[r] for r in self._resources)
        later = tuple(remaining[r] - resource_use.get(r, 0) for r in self._resources)
        if min(later) < 0:
            return float("inf")
        return float(self.value[(t + 1, *now)] - self.value[(t + 1, *later)])
