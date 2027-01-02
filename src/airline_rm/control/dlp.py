"""Deterministic linear program: treat demand as known and divisible."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from airline_rm.api.errors import AirlineRMError
from airline_rm.api.scenario import FloatArray, Scenario


@dataclass(frozen=True)
class DLPSolution:
    value: float
    sales: FloatArray
    duals: dict[str, float]


def incidence(scenario: Scenario) -> FloatArray:
    """``A[l, j]`` is the number of seats product ``j`` takes on resource ``l``."""
    return np.array(
        [[float(p.resource_use.get(r, 0)) for p in scenario.products] for r in scenario.capacity]
    )


def solve_dlp(
    scenario: Scenario,
    demand: FloatArray | None = None,
    *,
    capacity: Mapping[str, int] | None = None,
    integer: bool = False,
) -> DLPSolution:
    """Maximise fares subject to capacity and demand, by default those of the full season.

    ``duals`` are the non-negative marginal seat values, one optimal choice among possibly
    many when the program is degenerate. With ``integer`` they are not meaningful and are zero.
    """
    wanted = scenario.remaining_demand[0] if demand is None else demand
    fares = np.array([p.fare for p in scenario.products])
    seats = np.array([float((capacity or scenario.capacity)[r]) for r in scenario.capacity])
    result = linprog(
        -fares,
        A_ub=incidence(scenario),
        b_ub=seats,
        bounds=np.column_stack([np.zeros_like(wanted), wanted]),
        method="highs",
        integrality=np.ones(len(fares), dtype=np.int64) if integer else None,
    )
    if result.status != 0 or result.fun is None:
        raise AirlineRMError(f"linear program failed: {result.message}")
    raw = np.zeros(len(seats)) if integer else -np.asarray(result.ineqlin.marginals)
    duals = dict(zip(scenario.capacity, np.maximum(raw, 0.0).tolist(), strict=True))
    return DLPSolution(float(-result.fun), np.asarray(result.x), duals)
