"""Bid-price tables: the opportunity cost of seats, per resource."""

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from airline_rm import __version__
from airline_rm.api.errors import ScenarioMismatchError
from airline_rm.api.scenario import FloatArray, Scenario

SCHEMA_VERSION = 1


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

    def save(self, path: Path, *, method: str) -> None:
        """Write one ``.npz`` file holding the tables and their origin."""
        header = {
            "schema_version": SCHEMA_VERSION,
            "scenario_hash": self.scenario_hash,
            "method": method,
            "created_by_version": __version__,
            "resources": list(self.prices),
        }
        arrays = {f"table_{i}": table for i, table in enumerate(self.prices.values())}
        with path.open("wb") as file:
            np.savez_compressed(file, header=np.array(json.dumps(header)), **arrays)  # type: ignore[arg-type]

    @classmethod
    def load(
        cls, path: Path, scenario: Scenario, *, allow_mismatch: bool = False
    ) -> "BidPriceTable":
        """Read a table and refuse it if it was built for another scenario."""
        with np.load(path, allow_pickle=False) as data:
            header = json.loads(str(data["header"]))
            if header["schema_version"] != SCHEMA_VERSION:
                raise ScenarioMismatchError(
                    f"table schema {header['schema_version']} is not supported"
                )
            tables = {r: data[f"table_{i}"] for i, r in enumerate(header["resources"])}
        if header["scenario_hash"] != scenario.scenario_hash and not allow_mismatch:
            raise ScenarioMismatchError("the table was built for a different scenario")
        return cls(tables, header["scenario_hash"])
