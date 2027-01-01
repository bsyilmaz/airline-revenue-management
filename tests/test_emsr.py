import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.stats import poisson

from airline_rm.control.emsr import emsr_a_protection, emsr_b_protection, littlewood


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


def test_emsr_b_reduces_to_littlewood_for_two_classes() -> None:
    assert emsr_b_protection([200, 100], [12.0, 40.0]) == (littlewood(200, 100, 12.0),)


@given(st.lists(st.floats(0, 40), min_size=4, max_size=4), st.floats(0.5, 20))
def test_levels_are_nested_and_ignore_the_currency(means: list[float], scale: float) -> None:
    fares = [500.0, 320.0, 200.0, 120.0]
    levels = emsr_b_protection(fares, means)
    assert list(levels) == sorted(levels)
    scaled = emsr_b_protection([f * scale for f in fares], means)
    assert all(abs(a - b) <= 1 for a, b in zip(levels, scaled, strict=True))


def test_no_future_demand_means_no_protection() -> None:
    assert emsr_b_protection([3, 2, 1], [0, 0, 0]) == (0, 0)


def test_unsorted_fares_are_rejected() -> None:
    with pytest.raises(ValueError, match="decreasing"):
        emsr_b_protection([100, 200], [1, 1])


def test_both_heuristics_agree_for_two_classes() -> None:
    fares, means = [200.0, 100.0], [12.0, 40.0]
    assert emsr_a_protection(fares, means) == emsr_b_protection(fares, means)


def test_emsr_a_protects_more_when_classes_can_offset_each_other() -> None:
    fares, means = [110.0, 105.0, 100.0, 40.0], [10.0, 10.0, 10.0, 50.0]
    assert emsr_a_protection(fares, means)[-1] > emsr_b_protection(fares, means)[-1]
