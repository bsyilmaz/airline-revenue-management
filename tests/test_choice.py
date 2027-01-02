from airline_rm.api.types import MarketContext, Offer
from airline_rm.demand.choice import BuyDown, IndependentDemand
from airline_rm.demand.latent import LatentRequest
from airline_rm.demand.reference import s1_single_leg

CTX = MarketContext("AAA-BBB", 10.0)
OFFERS = (
    Offer("a", "Y", 300, {"L": 1}),
    Offer("b", "M", 200, {"L": 1}),
    Offer("c", "M", 150, {"L": 1}),
)


def test_customer_takes_the_cheapest_offer_of_the_wanted_product() -> None:
    assert IndependentDemand().choose(OFFERS, LatentRequest(0, 0, "M"), CTX) == 2


def test_customer_never_switches_product() -> None:
    assert IndependentDemand().choose(OFFERS, LatentRequest(0, 0, "Q"), CTX) is None


def test_buy_down_takes_the_cheapest_affordable_offer() -> None:
    scenario = s1_single_leg()
    offers = tuple(Offer(p.product_id, p.product_id, p.fare, {"LEG": 1}) for p in scenario.products)
    choice = BuyDown(scenario)
    assert choice.choose(offers, LatentRequest(0, 0, "F1"), CTX) == 3
    assert choice.choose(offers[:2], LatentRequest(0, 0, "F1"), CTX) == 1
    assert choice.choose(offers[:2], LatentRequest(0, 0, "F4"), CTX) is None
