import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from airline_rm.api.errors import PolicyError
from airline_rm.api.scenario import Product, Scenario
from airline_rm.api.types import Offer
from airline_rm.sim.ledger import Ledger

SCENARIO = Scenario(
    "two-legs",
    {"A": 3, "B": 2},
    (Product("LOCAL", 100, {"A": 1}), Product("THRU", 150, {"A": 1, "B": 1})),
    np.full((1, 2), 0.1),
)
LOCAL = Offer("l", "LOCAL", 100, {"A": 1})
THRU = Offer("t", "THRU", 150, {"A": 1, "B": 1})


@given(st.lists(st.sampled_from([LOCAL, THRU]), max_size=12))
def test_any_sales_sequence_conserves_seats_and_money(offers: list[Offer]) -> None:
    ledger = Ledger(SCENARIO)
    for offer in offers:
        before = dict(ledger.remaining)
        try:
            ledger.sell(offer)
        except PolicyError:
            assert dict(ledger.remaining) == before
        ledger.check()
        assert min(ledger.remaining.values()) >= 0


@pytest.mark.parametrize("price", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_prices_are_refused(price: float) -> None:
    with pytest.raises(PolicyError):
        Ledger(SCENARIO).sell(Offer("x", "LOCAL", price, {"A": 1}))


def test_views_are_read_only() -> None:
    with pytest.raises(TypeError):
        Ledger(SCENARIO).remaining["A"] = 99  # type: ignore[index]


def test_check_detects_a_tampered_balance() -> None:
    ledger = Ledger(SCENARIO)
    ledger.sell(LOCAL)
    ledger._remaining["A"] += 1
    with pytest.raises(AssertionError, match="seats not conserved"):
        ledger.check()


@given(st.lists(st.tuples(st.sampled_from(["sell", "cancel"]), st.integers(0, 9)), max_size=30))
def test_sales_and_cancellations_conserve_seats_and_money(steps: list[tuple[str, int]]) -> None:
    ledger = Ledger(SCENARIO, {"A": 4, "B": 3})
    for action, pick in steps:
        if action == "sell":
            try:
                ledger.sell(THRU if pick % 2 else LOCAL)
            except PolicyError:
                pass
        elif ledger.active:
            number = list(ledger.active)[pick % len(ledger.active)]
            ledger.cancel(number, refund=ledger.active[number].price * pick / 10)
        ledger.check()


def test_a_booking_is_cancelled_once_and_never_overrefunded() -> None:
    ledger = Ledger(SCENARIO)
    number = ledger.sell(LOCAL)
    with pytest.raises(PolicyError, match="refund"):
        ledger.cancel(number, 101)
    ledger.cancel(number, 40)
    assert ledger.revenue == 60
    assert ledger.remaining["A"] == 3
    with pytest.raises(PolicyError, match="already cancelled"):
        ledger.cancel(number, 0)
