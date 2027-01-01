import pytest

from airline_rm.demand.reference import s1_single_leg


@pytest.mark.parametrize("factor", [0.8, 1.0, 1.2, 1.5])
def test_s1_scales_total_demand(factor: float) -> None:
    scenario = s1_single_leg(factor)
    assert scenario.remaining_demand[0].sum() == pytest.approx(155 * factor)
    assert scenario.rates.sum(axis=1).max() < 1
