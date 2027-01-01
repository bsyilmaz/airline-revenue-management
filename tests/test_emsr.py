import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.stats import poisson

from airline_rm.control.emsr import littlewood


@given(st.floats(0, 80), st.floats(0.01, 1.0))
def test_littlewood_is_the_smallest_level_that_satisfies_the_rule(
    mean: float, ratio: float
) -> None:
    y = littlewood(1.0, ratio, mean)
    assert poisson.sf(y, mean) <= ratio
    assert y == 0 or poisson.sf(y - 1, mean) > ratio


def test_hand_checked_case() -> None:
    # Poisson(2): P(D>1)=0.594, P(D>2)=0.323, so half fare protects two seats.
    assert littlewood(200, 100, 2.0) == 2


def test_equal_fares_need_no_protection() -> None:
    assert littlewood(100, 100, 30.0) == 0


@pytest.mark.parametrize("args", [(100, 200, 1.0), (100, 0, 1.0), (100, 50, -1.0), (0, 0, 1.0)])
def test_invalid_input(args: tuple[float, float, float]) -> None:
    with pytest.raises(ValueError, match=r"fare|demand"):
        littlewood(*args)
