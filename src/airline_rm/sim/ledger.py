"""Inventory and revenue bookkeeping for one departure."""

from collections.abc import Mapping
from types import MappingProxyType

from airline_rm.api.errors import PolicyError
from airline_rm.api.scenario import Scenario
from airline_rm.api.types import Offer


class Ledger:
    """Applies sales and can prove that seats and money are conserved."""

    def __init__(self, scenario: Scenario) -> None:
        self._capacity = dict(scenario.capacity)
        self._remaining = dict(scenario.capacity)
        self._bookings = {p.product_id: 0 for p in scenario.products}
        self._sales: list[tuple[float, dict[str, int]]] = []
        self.revenue = 0.0

    @property
    def remaining(self) -> Mapping[str, int]:
        return MappingProxyType(self._remaining)

    @property
    def bookings(self) -> Mapping[str, int]:
        return MappingProxyType(self._bookings)

    def sell(self, offer: Offer) -> None:
        """Book one unit of ``offer``. Nothing changes if any resource is short."""
        if offer.product_id not in self._bookings:
            raise PolicyError(f"unknown product {offer.product_id}")
        if not (0 < offer.price < float("inf")):
            raise PolicyError(f"price must be positive and finite, got {offer.price}")
        for resource, units in offer.resource_use.items():
            if units < 1 or self._remaining.get(resource, 0) < units:
                raise PolicyError(f"offer {offer.offer_id} does not fit on {resource}")
        for resource, units in offer.resource_use.items():
            self._remaining[resource] -= units
        self._bookings[offer.product_id] += 1
        self._sales.append((offer.price, dict(offer.resource_use)))
        self.revenue += offer.price

    def check(self) -> None:
        """Recompute every balance from the list of sales."""
        used = dict.fromkeys(self._capacity, 0)
        for _, use in self._sales:
            for resource, units in use.items():
                used[resource] += units
        for resource, capacity in self._capacity.items():
            if self._remaining[resource] != capacity - used[resource]:
                raise AssertionError(f"seats not conserved on {resource}")
        if len(self._sales) != sum(self._bookings.values()):
            raise AssertionError("booking count does not match sales")
        total = sum(price for price, _ in self._sales)
        if abs(total - self.revenue) > 1e-9 * max(1.0, abs(total)):
            raise AssertionError("revenue does not match sales")
