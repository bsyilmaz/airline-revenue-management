"""Immutable value types exchanged between the simulator, policies and consumers."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType

_EMPTY: Mapping[str, float | str] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class MarketContext:
    """Everything a seller may see about a request. Never contains personal data."""

    market: str
    advance_days: float
    attributes: Mapping[str, float | str] = field(default_factory=lambda: _EMPTY)
    competitor_offers: tuple["Offer", ...] = ()


@dataclass(frozen=True, slots=True)
class ShoppingRequest:
    uid: int
    t: int
    context: MarketContext
    party_size: int = 1


@dataclass(frozen=True, slots=True)
class Offer:
    """One sellable option. ``price`` may be any positive number, not only a filed fare."""

    offer_id: str
    product_id: str
    price: float
    resource_use: Mapping[str, int]
    components: tuple[str, ...] = ()
    attributes: Mapping[str, float | str] = field(default_factory=lambda: _EMPTY)


@dataclass(frozen=True, slots=True)
class InventoryView:
    """Inventory before the decision of period ``t``."""

    t: int
    remaining: Mapping[str, int]
    bookings: Mapping[str, int]


class EventKind(StrEnum):
    BOOKED = "booked"
    NO_OFFER = "no_offer"
    REJECTED_BY_CUSTOMER = "rejected_by_customer"
    CANCELLED = "cancelled"
    NO_SHOW = "no_show"
    DENIED_BOARDING = "denied_boarding"


@dataclass(frozen=True, slots=True)
class Event:
    uid: int
    t: int
    kind: EventKind
    product_id: str | None = None
    amount: float = 0.0
