"""Reference scenarios used by tests and benchmarks. All numbers are assumptions."""

from airline_rm.api.scenario import Product, Scenario
from airline_rm.demand.curves import beta_rates

S1_FARES = (500.0, 320.0, 200.0, 120.0)
S1_MEANS = (20.0, 30.0, 45.0, 60.0)
# Beta shapes on the elapsed fraction of the season: expensive demand arrives late.
S1_SHAPES = ((5.0, 1.5), (3.0, 2.0), (2.0, 3.0), (1.5, 5.0))


def s1_single_leg(
    demand_factor: float = 1.0, *, capacity: int = 100, periods: int = 2000
) -> Scenario:
    """One flight, four fare classes. Mean demand is 155 at factor 1.0."""
    products = tuple(Product(f"F{i}", fare, {"LEG": 1}) for i, fare in enumerate(S1_FARES, 1))
    means = [m * demand_factor for m in S1_MEANS]
    rates = beta_rates(means, S1_SHAPES, periods)
    return Scenario(f"S1-{demand_factor:g}", {"LEG": capacity}, products, rates)


def s3_two_legs(demand_factor: float = 1.0, *, periods: int = 200) -> Scenario:
    """Two flights of ten seats with local and connecting passengers, two fares each.

    Small enough to solve exactly, so network heuristics can be compared with the optimum.
    """
    products = (
        Product("A-high", 300.0, {"A": 1}),
        Product("A-low", 120.0, {"A": 1}),
        Product("B-high", 260.0, {"B": 1}),
        Product("B-low", 100.0, {"B": 1}),
        Product("AB-high", 420.0, {"A": 1, "B": 1}),
        Product("AB-low", 180.0, {"A": 1, "B": 1}),
    )
    late, early = (4.0, 1.5), (1.5, 4.0)
    means = [m * demand_factor for m in (3.0, 6.0, 3.0, 6.0, 4.0, 6.0)]
    rates = beta_rates(means, (late, early) * 3, periods)
    return Scenario(f"S3-{demand_factor:g}", {"A": 10, "B": 10}, products, rates)
