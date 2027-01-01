"""Seat protection with Littlewood's rule and EMSR-b, assuming Poisson demand."""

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
