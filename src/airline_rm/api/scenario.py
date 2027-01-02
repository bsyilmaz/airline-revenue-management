"""Scenario: resources, products and the request process."""

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

from airline_rm.api.errors import ScenarioError

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Product:
    product_id: str
    fare: float
    resource_use: Mapping[str, int]


@dataclass(frozen=True)
class Scenario:
    """A selling season.

    ``rates[t, j]`` is the probability that period ``t`` brings a request for product ``j``.
    """

    name: str
    capacity: Mapping[str, int]
    products: tuple[Product, ...]
    rates: FloatArray
    market: str = "AAA-BBB"
    horizon_days: float = 360.0
    cancel_hazard: float = 0.0
    """Chance that a booking is cancelled in any one later period."""
    show_rate: float = 1.0
    """Chance that a booking held at departure shows up."""
    refund_share: float = 0.0
    """Share of the fare returned after a cancellation or a no-show."""
    denied_cost: float = 0.0
    """Cost per passenger who shows up and finds no seat."""

    def __post_init__(self) -> None:
        rates = np.array(self.rates, dtype=np.float64, copy=True)
        if rates.ndim != 2 or rates.shape[1] != len(self.products) or rates.shape[0] == 0:
            raise ScenarioError("rates must have shape (periods >= 1, number of products)")
        if not np.isfinite(rates).all() or (rates < 0).any():
            raise ScenarioError("rates must be finite and non-negative")
        peak = float(rates.sum(axis=1).max(initial=0.0))
        if peak > 1 + 1e-12:
            suggestion = math.ceil(rates.shape[0] * peak * 1.1)
            raise ScenarioError(
                f"more than one expected event in a period (peak {peak:.3f}); "
                f"use at least {suggestion} periods"
            )
        if not 0 <= self.cancel_hazard < 1 or not 0 < self.show_rate <= 1:
            raise ScenarioError("need 0 <= cancel_hazard < 1 and 0 < show_rate <= 1")
        if not 0 <= self.refund_share <= 1 or not 0 <= self.denied_cost < math.inf:
            raise ScenarioError(
                "need 0 <= refund_share <= 1 and a finite, non-negative denied_cost"
            )
        ids = [p.product_id for p in self.products]
        if len(set(ids)) != len(ids):
            raise ScenarioError("product ids must be unique")
        if any(c < 0 for c in self.capacity.values()):
            raise ScenarioError("capacity must be non-negative")
        for p in self.products:
            if not math.isfinite(p.fare) or p.fare < 0:
                raise ScenarioError(f"invalid fare for {p.product_id}")
            if not p.resource_use or not set(p.resource_use) <= set(self.capacity):
                raise ScenarioError(f"{p.product_id} must use at least one known resource")
            if any(units < 1 for units in p.resource_use.values()):
                raise ScenarioError(f"{p.product_id} must use a positive number of units")
        rates.setflags(write=False)
        object.__setattr__(self, "rates", rates)

    def with_demand(self, multiplier: float) -> "Scenario":
        """Same flight and products with every request rate multiplied."""
        return replace(self, name=f"{self.name}x{multiplier:g}", rates=self.rates * multiplier)

    def with_means(self, means: FloatArray) -> "Scenario":
        """Same booking curves with a different expected demand per product.

        A product without any demand has no curve to scale, so it must keep a mean of zero.
        """
        current = self.remaining_demand[0]
        wanted = np.asarray(means, dtype=np.float64)
        if wanted.shape != current.shape:
            raise ScenarioError("need one mean per product")
        if ((current == 0) & (wanted != 0)).any():
            raise ScenarioError("a product without demand has no booking curve to scale")
        factors = np.divide(wanted, current, out=np.zeros_like(wanted), where=current > 0)
        return replace(self, name=f"{self.name}-means", rates=self.rates * factors)

    @property
    def has_attrition(self) -> bool:
        """Whether some bookings do not turn into passengers."""
        return self.cancel_hazard > 0 or self.show_rate < 1

    @property
    def periods(self) -> int:
        return int(self.rates.shape[0])

    @cached_property
    def remaining_demand(self) -> FloatArray:
        """Expected requests from period ``t`` onward, shape ``(T + 1, products)``."""
        out = np.zeros((self.periods + 1, len(self.products)))
        out[:-1] = self.rates[::-1].cumsum(axis=0)[::-1]
        out.setflags(write=False)
        return out

    @cached_property
    def cumulative_rates(self) -> FloatArray:
        """Running sum of the rates over products within each period."""
        out = self.rates.cumsum(axis=1)
        out.setflags(write=False)
        return out

    @cached_property
    def scenario_hash(self) -> str:
        """Content hash. The name is a label and does not take part."""
        header = {
            "capacity": dict(sorted(self.capacity.items())),
            "products": [
                [p.product_id, p.fare, dict(sorted(p.resource_use.items()))] for p in self.products
            ],
            "shape": list(self.rates.shape),
            "market": self.market,
            "horizon_days": self.horizon_days,
            "attrition": [
                self.cancel_hazard,
                self.show_rate,
                self.refund_share,
                self.denied_cost,
            ],
        }
        digest = hashlib.sha256(json.dumps(header, sort_keys=True).encode())
        digest.update(self.rates.astype("<f8").tobytes())
        return digest.hexdigest()
