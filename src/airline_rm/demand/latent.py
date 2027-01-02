"""Customers drawn before any policy runs, so every policy faces the same people."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from airline_rm.api.scenario import Scenario

IntArray = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class LatentRequest:
    """A request together with the product the customer wants. Hidden from policies."""

    uid: int
    t: int
    product_id: str
    cancel_at: int | None = None
    """Period in which a booking would be cancelled, if it is made."""
    shows: bool = True


def departure_rng(seed: int, departure: int, stream: int) -> np.random.Generator:
    """Independent generator per (seed, departure, stream), regardless of call order."""
    return np.random.default_rng(
        np.random.SeedSequence(entropy=seed, spawn_key=(departure, stream))
    )


def draw_arrivals(scenario: Scenario, rng: np.random.Generator) -> tuple[IntArray, IntArray]:
    """Periods with a request and the index of the product wanted in each of them (ADR-002)."""
    u = rng.random(scenario.periods)
    cumulative = scenario.cumulative_rates
    periods = np.flatnonzero(u < cumulative[:, -1])
    products = (u[periods, None] >= cumulative[periods]).sum(axis=1)
    return periods, products


def draw_requests(
    scenario: Scenario, rng: np.random.Generator, attrition: np.random.Generator | None = None
) -> tuple[LatentRequest, ...]:
    """Draw at most one request per period with probabilities ``scenario.rates``.

    Cancellation and no-show are fixed in advance for every request, booked or not, and come
    from their own generator. Policies that accept different requests therefore still face the
    same people, and adding attrition does not change who asks.
    """
    periods, products = draw_arrivals(scenario, rng)
    ids = [p.product_id for p in scenario.products]
    cancel: list[int | None] = [None] * periods.size
    shows = [True] * periods.size
    if scenario.has_attrition:
        if attrition is None:
            raise ValueError("a scenario with attrition needs its own generator")
        if scenario.cancel_hazard > 0:
            when = periods + attrition.geometric(scenario.cancel_hazard, periods.size)
            cancel = [int(c) if c < scenario.periods else None for c in when]
        shows = (attrition.random(periods.size) < scenario.show_rate).tolist()
    return tuple(
        LatentRequest(uid, t, ids[j], c, s)
        for uid, (t, j, c, s) in enumerate(
            zip(periods.tolist(), products.tolist(), cancel, shows, strict=True)
        )
    )
