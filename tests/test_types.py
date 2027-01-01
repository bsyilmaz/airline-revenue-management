import dataclasses

import pytest

from airline_rm.api.types import InventoryView, MarketContext, Offer


def test_value_types_are_immutable() -> None:
    offer = Offer("o1", "Y", 100.0, {"L1": 1})
    with pytest.raises(dataclasses.FrozenInstanceError):
        offer.price = 1.0  # type: ignore[misc]


def test_default_attributes_cannot_be_shared_by_mutation() -> None:
    context = MarketContext("AAA-BBB", 30.0)
    with pytest.raises(TypeError):
        context.attributes["x"] = 1.0  # type: ignore[index]


def test_inventory_view_keeps_time_and_counts() -> None:
    view = InventoryView(3, {"L1": 5}, {"Y": 2})
    assert (view.t, view.remaining["L1"], view.bookings["Y"]) == (3, 5, 2)
