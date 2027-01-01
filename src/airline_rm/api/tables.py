"""Bid-price tables: the opportunity cost of seats, per resource."""

from collections.abc import Mapping

import numpy as np

from airline_rm.api.scenario import FloatArray, Scenario


class BidPriceTable:
    """``prices[resource][t, x]`` is the cost of one seat in period ``t`` with ``x`` left.

    The cost of a trip over several resources is the sum of its seats. That is exact for one
    resource and an approximation for a network.
    """

    def __init__(self, prices: Mapping[str, FloatArray], scenario_hash: str) -> None:
        self.prices = dict(prices)
        self.scenario_hash = scenario_hash
        for resource, table in self.prices.items():
            if table.ndim != 2 or not np.isposinf(table[:, 0]).all():
                raise ValueError(f"{resource}: need shape [T, C+1] and infinite cost at x = 0")

    @classmethod
    def constant(cls, scenario: Scenario, price: Mapping[str, float]) -> "BidPriceTable":
        """The same price in every period and at every positive seat count."""
        prices = {}
        for resource, seats in scenario.capacity.items():
            table = np.full((scenario.periods, seats + 1), float(price[resource]))
            table[:, 0] = np.inf
            prices[resource] = table
        return cls(prices, scenario.scenario_hash)

    def cost(self, t: int, remaining: Mapping[str, int], resource_use: Mapping[str, int]) -> float:
        total = 0.0
        for resource, units in resource_use.items():
            seats = remaining[resource]
            if units > seats:
                return float("inf")
            row = self.prices[resource][t]
            total += float(sum(row[seats - k] for k in range(units)))
        return total
