"""Inventory and revenue bookkeeping for one departure."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from airline_rm.api.errors import PolicyError
from airline_rm.api.scenario import Scenario
from airline_rm.api.types import Offer


@dataclass(frozen=True, slots=True)
class Booking:
    product_id: str
    price: float
    resource_use: Mapping[str, int]


class Ledger:
    """Applies sales, refunds and costs, and can prove that seats and money are conserved.

    ``authorised`` is how many seats may be sold. It can exceed the physical capacity when the
    flight is overbooked.
    """

    def __init__(self, scenario: Scenario, authorised: Mapping[str, int] | None = None) -> None:
        self._authorised = dict(scenario.capacity if authorised is None else authorised)
        if set(self._authorised) != set(scenario.capacity):
            raise PolicyError("authorised levels must cover exactly the scenario's resources")
        self._remaining = dict(self._authorised)
        self._bookings = {p.product_id: 0 for p in scenario.products}
        self._active: dict[int, Booking] = {}
        self._sold = 0.0
        self._paid_out = 0.0
        self._entries: list[float] = []
        self._next_id = 0

    @property
    def revenue(self) -> float:
        """Sales minus refunds and denied-boarding costs."""
        return self._sold - self._paid_out

    @property
    def remaining(self) -> Mapping[str, int]:
        return MappingProxyType(self._remaining)

    @property
    def bookings(self) -> Mapping[str, int]:
        return MappingProxyType(self._bookings)

    @property
    def active(self) -> Mapping[int, Booking]:
        """Bookings that have not been cancelled, oldest first."""
        return MappingProxyType(self._active)

    def sell(self, offer: Offer) -> int:
        """Book one unit of ``offer`` and return its booking number.

        Nothing changes if any resource is short.
        """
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
        number = self._next_id
        self._next_id += 1
        self._active[number] = Booking(offer.product_id, offer.price, dict(offer.resource_use))
        self._sold += offer.price
        self._entries.append(offer.price)
        return number

    def cancel(self, number: int, refund: float) -> Booking:
        """Free the seats of a booking and pay back ``refund``."""
        if number not in self._active:
            raise PolicyError(f"booking {number} does not exist or is already cancelled")
        booking = self._active[number]
        if not 0 <= refund <= booking.price:
            raise PolicyError("a refund must lie between zero and the price paid")
        del self._active[number]
        for resource, units in booking.resource_use.items():
            self._remaining[resource] += units
        self._bookings[booking.product_id] -= 1
        self.pay(refund)
        return booking

    def pay(self, amount: float) -> None:
        """Record money going out, such as a refund or compensation."""
        if not 0 <= amount < float("inf"):
            raise PolicyError("a payment must be finite and non-negative")
        self._paid_out += amount
        self._entries.append(-amount)

    def check(self) -> None:
        """Recompute every balance from active bookings and money entries."""
        used = dict.fromkeys(self._authorised, 0)
        counts = dict.fromkeys(self._bookings, 0)
        for booking in self._active.values():
            counts[booking.product_id] += 1
            for resource, units in booking.resource_use.items():
                used[resource] += units
        for resource, level in self._authorised.items():
            if self._remaining[resource] != level - used[resource] or self._remaining[resource] < 0:
                raise AssertionError(f"seats not conserved on {resource}")
        if counts != self._bookings:
            raise AssertionError("booking counts do not match active bookings")
        total = sum(self._entries)
        if abs(total - self.revenue) > 1e-9 * max(1.0, self._sold):
            raise AssertionError("revenue does not match money entries")
