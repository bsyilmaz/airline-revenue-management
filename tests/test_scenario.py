from dataclasses import replace

import numpy as np
import pytest

from airline_rm.api.errors import ScenarioError
from airline_rm.api.scenario import Product, Scenario


def make(
    rates: object = ((0.5, 0.5), (0.1, 0.2)), name: str = "s", fare: float = 200.0
) -> Scenario:
    products = (Product("H", fare, {"L": 1}), Product("L", 100.0, {"L": 1}))
    return Scenario(name, {"L": 3}, products, np.array(rates, dtype=float))


def test_remaining_demand_sums_the_future() -> None:
    np.testing.assert_allclose(make().remaining_demand, [[0.6, 0.7], [0.1, 0.2], [0, 0]])


def test_overloaded_period_is_rejected_with_a_longer_horizon() -> None:
    with pytest.raises(ScenarioError, match="use at least 4 periods"):
        make(((0.9, 0.6), (0.1, 0.1)))


@pytest.mark.parametrize("bad", [((np.nan, 0.1),), ((-0.1, 0.1),), ((0.1,),)])
def test_bad_rates_fail_loudly(bad: object) -> None:
    with pytest.raises(ScenarioError):
        make(bad)


def test_nan_fare_fails_loudly() -> None:
    with pytest.raises(ScenarioError, match="invalid fare"):
        make(fare=float("nan"))


def test_hash_follows_content_not_name() -> None:
    assert make(name="a").scenario_hash == make(name="b").scenario_hash
    assert make(fare=201.0).scenario_hash != make().scenario_hash


def test_rates_are_copied_and_read_only() -> None:
    source = np.full((2, 2), 0.1)
    products = (Product("H", 2.0, {"L": 1}), Product("L", 1.0, {"L": 1}))
    scenario = Scenario("s", {"L": 1}, products, source)
    source[0, 0] = 0.9
    assert scenario.rates[0, 0] == 0.1
    with pytest.raises(ValueError, match="read-only"):
        scenario.rates[0, 0] = 0.5


def test_scaled_demand_keeps_everything_else() -> None:
    base = make(((0.2, 0.3),))
    scaled = base.with_demand(0.5)
    np.testing.assert_allclose(scaled.remaining_demand, base.remaining_demand / 2)
    assert scaled.products == base.products
    with pytest.raises(ScenarioError, match="periods"):
        base.with_demand(3)


@pytest.mark.parametrize(
    "change",
    [{"cancel_hazard": 1.0}, {"show_rate": 0.0}, {"refund_share": 1.1}, {"denied_cost": -1.0}],
)
def test_attrition_is_validated_and_part_of_the_hash(change: dict[str, float]) -> None:
    with pytest.raises(ScenarioError):
        replace(make(), **change)
    valid = replace(make(), show_rate=0.9)
    assert valid.has_attrition
    assert not make().has_attrition
    assert valid.scenario_hash != make().scenario_hash


def test_means_are_set_per_product_on_the_same_curve() -> None:
    base = make(((0.2, 0.0), (0.1, 0.0)))
    np.testing.assert_allclose(
        base.with_means(np.array([0.6, 0.0])).rates, [[0.4, 0.0], [0.2, 0.0]]
    )
    with pytest.raises(ScenarioError, match="no booking curve"):
        base.with_means(np.array([0.3, 0.1]))
