"""How many seats to sell when some passengers will not show up."""

from scipy.stats import binom


def expected_denied(bookings: int, capacity: int, show: float) -> float:
    """Expected number of passengers without a seat if every booking shows independently.

    Uses ``E[(Y_{y+1} - C)+] - E[(Y_y - C)+] = show * P(Y_y >= C)``.
    """
    return float(sum(show * binom.sf(capacity - 1, y, show) for y in range(capacity, bookings)))


def authorised_bookings(
    capacity: int, show: float, kept_revenue: float, denied_cost: float, *, maximum: int = 10_000
) -> int:
    """Largest booking level at which one more booking still pays.

    ``kept_revenue`` is what an extra booking earns on average, after refunds to no-shows.
    ``denied_cost`` is compensation, rebooking and goodwill per passenger left behind. Demand is
    assumed to be high enough to reach the limit, so this is an upper level, not a forecast.
    """
    if capacity < 0 or not 0 < show <= 1:
        raise ValueError("capacity must be non-negative and the show rate in (0, 1]")
    if kept_revenue < 0 or denied_cost <= 0:
        raise ValueError("kept revenue must be non-negative and the denied cost positive")
    if capacity == 0:
        return 0
    if kept_revenue >= show * denied_cost:
        raise ValueError("a booking that earns more than it can cost has no finite limit")
    level = capacity
    # The expected cost of one more booking rises with the level, so the first loss is the end.
    while level < maximum and kept_revenue >= show * denied_cost * binom.sf(
        capacity - 1, level, show
    ):
        level += 1
    return level
