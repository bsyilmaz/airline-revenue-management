"""Reference simulator. Clarity over speed; a faster engine must reproduce it exactly."""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from airline_rm.api.errors import PolicyError
from airline_rm.api.protocols import ChoiceModel, SellerPolicy
from airline_rm.api.scenario import FloatArray, Scenario
from airline_rm.api.types import Event, EventKind, InventoryView, MarketContext, ShoppingRequest
from airline_rm.demand.choice import IndependentDemand
from airline_rm.demand.latent import LatentRequest, departure_rng, draw_requests
from airline_rm.sim.ledger import Ledger

DEMAND_STREAM = 0
POLICY_STREAM = 1


@dataclass(frozen=True)
class SimResult:
    """Outcome per departure. Index ``d`` is the same demand path for every policy."""

    seller: str
    scenario_hash: str
    seed: int
    revenue: FloatArray
    seats_sold: FloatArray
    capacity: int
    events: tuple[tuple[Event, ...], ...] = field(default=(), repr=False)

    @property
    def load_factor(self) -> float:
        return float(self.seats_sold.mean() / self.capacity) if self.capacity else 0.0


def run_departure(
    scenario: Scenario,
    policy: SellerPolicy,
    requests: tuple[LatentRequest, ...],
    choice: ChoiceModel,
) -> tuple[Ledger, tuple[Event, ...]]:
    """Offer, let the customer choose, book. The policy only ever sees the public request."""
    ledger = Ledger(scenario)
    log: list[Event] = []
    days_per_period = scenario.horizon_days / scenario.periods
    for latent in requests:
        context = MarketContext(scenario.market, (scenario.periods - latent.t) * days_per_period)
        request = ShoppingRequest(latent.uid, latent.t, context)
        view = InventoryView(latent.t, ledger.remaining, ledger.bookings)
        offers = policy.offer(request, view)
        if not offers:
            event = Event(latent.uid, latent.t, EventKind.NO_OFFER)
        else:
            pick = choice.choose(offers, latent, context)
            if pick is None:
                event = Event(latent.uid, latent.t, EventKind.REJECTED_BY_CUSTOMER)
            else:
                chosen = offers[pick]
                ledger.sell(chosen)
                event = Event(
                    latent.uid, latent.t, EventKind.BOOKED, chosen.product_id, chosen.price
                )
        policy.observe(event)
        log.append(event)
    ledger.check()
    return ledger, tuple(log)


def simulate(
    scenario: Scenario,
    policies: Mapping[str, SellerPolicy],
    *,
    n_departures: int,
    seed: int,
    choice: ChoiceModel | None = None,
    keep_events: bool = False,
) -> SimResult:
    """Simulate independent departures for one seller.

    ``policies`` is a mapping because several sellers will share a market later; exactly one
    is supported now. Runs with the same seed see identical customers whatever the policy.
    """
    if len(policies) != 1:
        raise PolicyError("exactly one seller is supported for now")
    if n_departures < 1:
        raise ValueError("n_departures must be at least 1")
    seller, policy = next(iter(policies.items()))
    model = choice if choice is not None else IndependentDemand()
    revenue = np.zeros(n_departures)
    sold = np.zeros(n_departures)
    events: list[tuple[Event, ...]] = []
    for d in range(n_departures):
        policy.reset(scenario, departure_rng(seed, d, POLICY_STREAM))
        requests = draw_requests(scenario, departure_rng(seed, d, DEMAND_STREAM))
        ledger, log = run_departure(scenario, policy, requests, model)
        revenue[d] = ledger.revenue
        sold[d] = sum(scenario.capacity.values()) - sum(ledger.remaining.values())
        if keep_events:
            events.append(log)
    capacity = sum(scenario.capacity.values())
    return SimResult(seller, scenario.scenario_hash, seed, revenue, sold, capacity, tuple(events))
