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
