"""Seat protection with Littlewood's rule and EMSR-b, assuming Poisson demand."""

from collections.abc import Sequence
from itertools import pairwise

from scipy.stats import poisson


def littlewood(high_fare: float, low_fare: float, high_mean: float) -> int:
    """Smallest ``y`` with ``P(D_high > y) <= low_fare / high_fare``.

    Keep ``y`` seats for the high fare: the next seat is worth less to it than a sure low sale.
    """
    if not 0 <= low_fare <= high_fare or high_fare <= 0:
        raise ValueError("fares must satisfy 0 <= low <= high and high > 0")
    if high_mean < 0:
        raise ValueError("mean demand must be non-negative")
    if low_fare == 0:
        raise ValueError("a zero low fare would protect an unbounded number of seats")
    ratio = low_fare / high_fare
    y = max(0, int(poisson.isf(ratio, high_mean)))
    # The quantile function may be off by one when the tail equals the ratio up to rounding.
    while y > 0 and poisson.sf(y - 1, high_mean) <= ratio:
        y -= 1
    while poisson.sf(y, high_mean) > ratio:
        y += 1
    return y


def _check_classes(fares: Sequence[float], means: Sequence[float]) -> None:
    if len(fares) != len(means) or not fares:
        raise ValueError("fares and means must be non-empty and of equal length")
    if any(a <= b for a, b in pairwise(fares)):
        raise ValueError("fares must be strictly decreasing")


def emsr_a_protection(fares: Sequence[float], means: Sequence[float]) -> tuple[int, ...]:
    """Protect each higher class separately against class ``i + 1`` and add the levels.

    The older heuristic. Summing ignores that high demand of one class can be offset by low
    demand of another, so it usually protects too many seats.
    """
    _check_classes(fares, means)
    levels: list[int] = []
    for i in range(1, len(fares)):
        level = sum(littlewood(fares[k], fares[i], means[k]) for k in range(i))
        levels.append(max(level, levels[-1] if levels else 0))
    return tuple(levels)


def emsr_b_protection(fares: Sequence[float], means: Sequence[float]) -> tuple[int, ...]:
    """Nested protection levels ``y_1 <= ... <= y_{n-1}``, fares in decreasing order.

    Classes ``1..i`` are merged into one class with their demand-weighted average fare, then
    Littlewood's rule is applied against class ``i + 1``.
    """
    _check_classes(fares, means)
    levels: list[int] = []
    for i in range(1, len(fares)):
        demand = sum(means[:i])
        level = 0
        if demand > 0:
            average = sum(f * m for f, m in zip(fares[:i], means[:i], strict=True)) / demand
            level = littlewood(max(average, fares[i]), fares[i], demand)
        levels.append(max(level, levels[-1] if levels else 0))
    return tuple(levels)
