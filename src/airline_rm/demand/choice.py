"""Customer choice models."""

from collections.abc import Sequence

from airline_rm.api.protocols import LatentCustomer
from airline_rm.api.types import MarketContext, Offer


class IndependentDemand:
    """Each customer wants exactly one product and leaves if it is not offered."""

    def choose(
        self, offers: Sequence[Offer], latent: LatentCustomer, ctx: MarketContext
    ) -> int | None:
        matches = [i for i, o in enumerate(offers) if o.product_id == latent.product_id]
        return min(matches, key=lambda i: offers[i].price) if matches else None
