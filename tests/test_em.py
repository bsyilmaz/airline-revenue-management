import numpy as np
import pytest

from airline_rm.estimate.em import EstimationError, em_normal, em_poisson


def censored(mean: float, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    demand, limit = rng.poisson(mean, n), rng.integers(int(mean * 0.7), int(mean * 1.4), n)
    return np.minimum(demand, limit), demand >= limit


@pytest.mark.parametrize("estimator", [em_poisson, em_normal])
def test_recovers_demand_that_plain_averaging_misses(estimator: object) -> None:
    sales, closed = censored(20.0, 20_000, 1)
    estimate = estimator(sales, closed)  # type: ignore[operator]
    assert sales.mean() < 18.5
    assert estimate.mean == pytest.approx(20.0, abs=0.35)


@pytest.mark.parametrize("estimator", [em_poisson, em_normal])
def test_without_censoring_it_is_the_sample_mean(estimator: object) -> None:
    sales = [12, 15, 9, 20]
    estimate = estimator(sales, [False] * 4)  # type: ignore[operator]
    assert estimate.mean == pytest.approx(14)


def test_poisson_result_satisfies_the_likelihood_equation() -> None:
    from scipy.optimize import minimize_scalar
    from scipy.stats import poisson

    sales, closed = censored(8.0, 60, 2)

    def loss(mu: float) -> float:
        seen = poisson.logpmf(sales[~closed], mu).sum()
        return -float(seen + poisson.logsf(sales[closed] - 1, mu).sum())

    direct = minimize_scalar(loss, bounds=(0.1, 40), method="bounded", options={"xatol": 1e-8})
    assert em_poisson(sales, closed).mean == pytest.approx(direct.x, rel=1e-4)


@pytest.mark.parametrize("estimator", [em_poisson, em_normal])
def test_all_censored_data_is_an_error_not_a_number(estimator: object) -> None:
    with pytest.raises(EstimationError, match="censored"):
        estimator([5, 6], [True, True])  # type: ignore[operator]


def test_no_demand_at_all() -> None:
    assert em_poisson([0, 0, 0], [False] * 3).mean == 0
