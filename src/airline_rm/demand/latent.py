"""Customers drawn before any policy runs, so every policy faces the same people."""

from dataclasses import dataclass

import numpy as np

from airline_rm.api.scenario import Scenario


@dataclass(frozen=True, slots=True)
class LatentRequest:
    """A request together with the product the customer wants. Hidden from policies."""

    uid: int
    t: int
    product_id: str


def departure_rng(seed: int, departure: int, stream: int) -> np.random.Generator:
    """Independent generator per (seed, departure, stream), regardless of call order."""
    return np.random.default_rng(
        np.random.SeedSequence(entropy=seed, spawn_key=(departure, stream))
    )


def draw_requests(scenario: Scenario, rng: np.random.Generator) -> tuple[LatentRequest, ...]:
    """Draw at most one request per period with probabilities ``scenario.rates`` (ADR-002)."""
    u = rng.random(scenario.periods)
    cumulative = scenario.rates.cumsum(axis=1)
    periods = np.flatnonzero(u < cumulative[:, -1])
    chosen = (u[periods, None] >= cumulative[periods]).sum(axis=1)
    return tuple(
        LatentRequest(uid, int(t), scenario.products[int(j)].product_id)
        for uid, (t, j) in enumerate(zip(periods, chosen, strict=True))
    )
