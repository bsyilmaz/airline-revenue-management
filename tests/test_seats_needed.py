import numpy as np
import pytest

from airline_rm.api.types import InventoryView, MarketContext, ShoppingRequest
from airline_rm.control.dp_policy import DPPolicy
from airline_rm.control.emsr_policy import EMSRaPolicy, EMSRbPolicy
from airline_rm.control.fcfs import FCFS
from airline_rm.demand.reference import s1_single_leg

SCENARIO = s1_single_leg(1.2, capacity=30, periods=600)


@pytest.mark.parametrize(
    "policy",
    [FCFS(), EMSRaPolicy(SCENARIO, 7), EMSRbPolicy(SCENARIO, 1), DPPolicy(SCENARIO)],
    ids=["fcfs", "emsr-a", "emsr-b", "dp"],
)
def test_thresholds_reproduce_every_decision(policy: FCFS | EMSRbPolicy | DPPolicy) -> None:
    policy.reset(SCENARIO, np.random.default_rng(0))
    needed = policy.seats_needed(SCENARIO)
    for t in range(0, SCENARIO.periods, 37):
        request = ShoppingRequest(0, t, MarketContext("AAA-BBB", 1.0))
        for seats in range(31):
            offers = policy.offer(request, InventoryView(t, {"LEG": seats}, {}))
            offered = {o.product_id for o in offers}
            pairs = zip(SCENARIO.products, needed[t], strict=True)
            expected = {p.product_id for p, n in pairs if seats >= n}
            assert offered == expected
