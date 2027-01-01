from airline_rm.api.types import MarketContext, Offer
from airline_rm.demand.choice import IndependentDemand
from airline_rm.demand.latent import LatentRequest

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
