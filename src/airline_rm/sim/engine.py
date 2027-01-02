"""Reference simulator. Clarity over speed; a faster engine must reproduce it exactly."""

import heapq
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
ATTRITION_STREAM = 2


@dataclass(frozen=True)
class SimResult:
    """Outcome per departure. Index ``d`` is the same demand path for every policy."""

    seller: str
    scenario_hash: str
    seed: int
    revenue: FloatArray
    seats_sold: FloatArray
    """Occupied seats at departure, summed over resources."""
    capacity: int
    events: tuple[tuple[Event, ...], ...] = field(default=(), repr=False)
    denied: FloatArray | None = None
    """Passengers left behind per departure, when attrition or overbooking is simulated."""

    @property
    def load_factor(self) -> float:
        return float(self.seats_sold.mean() / self.capacity) if self.capacity else 0.0


@dataclass(frozen=True)
class Departure:
    ledger: Ledger
    log: tuple[Event, ...]
    occupied: int
    denied: int


def run_departure(
    scenario: Scenario,
    policy: SellerPolicy,
    requests: tuple[LatentRequest, ...],
    choice: ChoiceModel,
    authorised: Mapping[str, int] | None = None,
) -> Departure:
    """Offer, let the customer choose, book. The policy only ever sees the public request."""
    ledger = Ledger(scenario, authorised)
    log: list[Event] = []
    pending: list[tuple[int, int, LatentRequest]] = []  # cancellations by period
    booked: dict[int, LatentRequest] = {}
    days_per_period = scenario.horizon_days / scenario.periods

    def record(event: Event) -> None:
        policy.observe(event)
        log.append(event)

    def cancel_until(period: int) -> None:
        while pending and pending[0][0] <= period:
            when, number, latent = heapq.heappop(pending)
            refund = ledger.active[number].price * scenario.refund_share
            booking = ledger.cancel(number, refund)
            del booked[number]
            record(Event(latent.uid, when, EventKind.CANCELLED, booking.product_id, -refund))

    for latent in requests:
        cancel_until(latent.t)
        context = MarketContext(scenario.market, (scenario.periods - latent.t) * days_per_period)
        request = ShoppingRequest(latent.uid, latent.t, context)
        view = InventoryView(latent.t, ledger.remaining, ledger.bookings)
        offers = policy.offer(request, view)
        if not offers:
            record(Event(latent.uid, latent.t, EventKind.NO_OFFER))
            continue
        pick = choice.choose(offers, latent, context)
        if pick is None:
            record(Event(latent.uid, latent.t, EventKind.REJECTED_BY_CUSTOMER))
            continue
        chosen = offers[pick]
        number = ledger.sell(chosen)
        booked[number] = latent
        if latent.cancel_at is not None:
            heapq.heappush(pending, (latent.cancel_at, number, latent))
        record(Event(latent.uid, latent.t, EventKind.BOOKED, chosen.product_id, chosen.price))
    cancel_until(scenario.periods - 1)

    present = []
    for number, latent in booked.items():
        booking = ledger.active[number]
        if latent.shows:
            present.append((latent, booking))
            continue
        refund = booking.price * scenario.refund_share
        ledger.pay(refund)
        record(Event(latent.uid, scenario.periods, EventKind.NO_SHOW, booking.product_id, -refund))
    occupied = sum(sum(b.resource_use.values()) for _, b in present)
    denied = 0
    if len(scenario.capacity) == 1:
        # Every passenger uses one leg, so whoever does not fit is simply left behind.
        excess = occupied - next(iter(scenario.capacity.values()))
        for latent, booking in reversed(present):
            if excess <= 0:
                break
            units = sum(booking.resource_use.values())
            excess -= units
            occupied -= units
            denied += 1
            ledger.pay(scenario.denied_cost)
            record(
                Event(
                    latent.uid,
                    scenario.periods,
                    EventKind.DENIED_BOARDING,
                    booking.product_id,
                    -scenario.denied_cost,
                )
            )
    ledger.check()
    return Departure(ledger, tuple(log), occupied, denied)


def simulate(
    scenario: Scenario,
    policies: Mapping[str, SellerPolicy],
    *,
    n_departures: int,
    seed: int,
    choice: ChoiceModel | None = None,
    authorised: Mapping[str, int] | None = None,
    keep_events: bool = False,
) -> SimResult:
    """Simulate independent departures for one seller.

    ``policies`` is a mapping because several sellers will share a market later; exactly one
    is supported now. Runs with the same seed see identical customers whatever the policy.
    ``authorised`` lets the seller book more seats than exist; policies then see the seats left
    to sell, not the physical ones.
    """
    if len(policies) != 1:
        raise PolicyError("exactly one seller is supported for now")
    if n_departures < 1:
        raise ValueError("n_departures must be at least 1")
    if authorised is not None and len(scenario.capacity) != 1:
        raise PolicyError("overbooking is supported on one leg only")
    seller, policy = next(iter(policies.items()))
    model = choice if choice is not None else IndependentDemand()
    revenue, occupied, denied = (np.zeros(n_departures) for _ in range(3))
    events: list[tuple[Event, ...]] = []
    for d in range(n_departures):
        policy.reset(scenario, departure_rng(seed, d, POLICY_STREAM))
        attrition = departure_rng(seed, d, ATTRITION_STREAM) if scenario.has_attrition else None
        requests = draw_requests(scenario, departure_rng(seed, d, DEMAND_STREAM), attrition)
        result = run_departure(scenario, policy, requests, model, authorised)
        revenue[d] = result.ledger.revenue
        occupied[d] = result.occupied
        denied[d] = result.denied
        if keep_events:
            events.append(result.log)
    return SimResult(
        seller,
        scenario.scenario_hash,
        seed,
        revenue,
        occupied,
        sum(scenario.capacity.values()),
        tuple(events),
        denied,
    )
