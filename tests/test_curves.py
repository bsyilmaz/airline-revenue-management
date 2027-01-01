import numpy as np
import pytest

from airline_rm.api.errors import ScenarioError
from airline_rm.demand.curves import beta_rates


def test_columns_sum_to_the_requested_means() -> None:
    rates = beta_rates([20, 60], [(5, 1.5), (1.5, 5)], 500)
    np.testing.assert_allclose(rates.sum(axis=0), [20, 60])


def test_uniform_curve_is_flat() -> None:
    np.testing.assert_allclose(beta_rates([10], [(1, 1)], 20), 0.5)


def test_early_curve_arrives_before_late_curve() -> None:
    rates = beta_rates([1, 1], [(5, 1.5), (1.5, 5)], 200)
    late, early = np.arange(200) @ rates
    assert early < late


def test_mismatched_inputs_are_rejected() -> None:
    with pytest.raises(ScenarioError):
        beta_rates([1, 2], [(1, 1)], 10)
