import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

from airline_rm.api.controls import BookingControls
from airline_rm.api.errors import ScenarioError
from airline_rm.control.emsr import emsr_b_protection
from airline_rm.demand.reference import S1_FARES, S1_MEANS


def build(total: int, protection: tuple[int, ...]) -> BookingControls:
    return BookingControls.from_protection(
        departure_key="XX1-2027-05-01-AAA-BBB",
        cabin="Y",
        physical_capacity=100,
        authorised_total=total,
        class_codes=("A", "B", "C", "D"),
        protection=protection,
        control_version=3,
    )


def test_limits_from_emsr_b() -> None:
    protection = emsr_b_protection(S1_FARES, S1_MEANS)
    controls = build(107, protection)
    assert controls.limits == (107, *(107 - y for y in protection))
    data = json.loads(controls.to_json(generated_at="2027-01-02T00:00:00Z"))
    assert data["nesting"] == "standard"
    assert [c["rank"] for c in data["classes"]] == [1, 2, 3, 4]
    assert data["classes"][0]["limit"] == data["authorised_total"] == 107


@given(st.integers(0, 200), st.tuples(*[st.integers(0, 300)] * 3))
def test_any_protection_gives_valid_nested_limits(total: int, raw: tuple[int, ...]) -> None:
    limits = build(total, raw).limits
    assert limits[0] == total
    assert list(limits) == sorted(limits, reverse=True)
    assert limits[-1] >= 0


@pytest.mark.parametrize("limits", [(10, 12), (9, 5), (10, -1)])
def test_inconsistent_limits_are_refused(limits: tuple[int, int]) -> None:
    with pytest.raises(ScenarioError):
        BookingControls("k", "Y", 10, 10, ("A", "B"), limits, 1)
