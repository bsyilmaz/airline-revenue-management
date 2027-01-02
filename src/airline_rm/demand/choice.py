"""Customer choice models."""

from collections.abc import Sequence

from airline_rm.api.protocols import LatentCustomer
from airline_rm.api.scenario import Scenario
from airline_rm.api.types import MarketContext, Offer


class IndependentDemand:
    """Each customer wants exactly one product and leaves if it is not offered."""

    def choose(
        self, offers: Sequence[Offer], latent: LatentCustomer, ctx: MarketContext
    ) -> int | None:
        matches = [i for i, o in enumerate(offers) if o.product_id == latent.product_id]
        return min(matches, key=lambda i: offers[i].price) if matches else None


class BuyDown:
    """Each customer knows a fare they would pay and takes the cheapest offer up to it.

    An open cheap class then steals sales from dearer ones, which independent demand denies.
    """

    def __init__(self, scenario: Scenario) -> None:
        self._limit = {p.product_id: p.fare for p in scenario.products}

    def choose(
        self, offers: Sequence[Offer], latent: LatentCustomer, ctx: MarketContext
    ) -> int | None:
        limit = self._limit[latent.product_id]
        affordable = [i for i, o in enumerate(offers) if o.price <= limit]
        return min(affordable, key=lambda i: offers[i].price) if affordable else None
