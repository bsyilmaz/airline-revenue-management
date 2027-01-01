"""Behaviour that consumers implement or receive."""

from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from airline_rm.api.scenario import Scenario
from airline_rm.api.types import Event, InventoryView, MarketContext, Offer, ShoppingRequest


@runtime_checkable
class SellerPolicy(Protocol):
    """Decides what to offer. Sees requests and inventory, never the customer's latent choice."""

    def reset(self, scenario: Scenario, rng: np.random.Generator) -> None: ...

    def offer(self, req: ShoppingRequest, inv: InventoryView) -> tuple[Offer, ...]: ...

    def observe(self, event: Event) -> None: ...


class LatentCustomer(Protocol):
    """Hidden state of a customer. Owned by the environment."""

    @property
    def product_id(self) -> str: ...


class ChoiceModel(Protocol):
    """Owned by the environment and never passed to a policy."""

    def choose(
        self, offers: Sequence[Offer], latent: LatentCustomer, ctx: MarketContext
    ) -> int | None: ...


@runtime_checkable
class OpportunityCostProvider(Protocol):
    def cost(self, t: int, remaining: Mapping[str, int], resource_use: Mapping[str, int]) -> float:
        """Opportunity cost of a sale in period ``t``; ``+inf`` exactly when it cannot fit."""
        ...
