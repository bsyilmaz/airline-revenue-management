from collections.abc import Mapping

import numpy as np
import pytest

from airline_rm.api.scenario import Scenario
from airline_rm.api.tables import BidPriceTable
from airline_rm.api.types import InventoryView, Offer, ShoppingRequest
from airline_rm.control.cost_policy import CostPolicy
from airline_rm.control.decomposition import decompose
from airline_rm.control.dlp import solve_dlp
from airline_rm.control.fcfs import FCFS
from airline_rm.control.network_dp import ExactNetworkCost
from airline_rm.control.resolve import AllocationPolicy, ResolvedBidPricePolicy
from airline_rm.demand.reference import s3_two_legs
from airline_rm.testing.contracts import ContractViolation, check_cost_provider, check_policy

SCENARIO = s3_two_legs(1.2)


def test_all_network_policies_keep_the_contract() -> None:
    table = decompose(SCENARIO, solve_dlp(SCENARIO).duals).table
    for provider in (table, ExactNetworkCost(SCENARIO)):
        check_cost_provider(provider, SCENARIO)
        check_policy(CostPolicy(provider), SCENARIO)
    for policy in (
        FCFS(),
        AllocationPolicy(SCENARIO, 5),
        ResolvedBidPricePolicy(SCENARIO, 5),
    ):
        check_policy(policy, SCENARIO)


def test_a_policy_that_remembers_the_last_run_is_caught() -> None:
    class Moody(FCFS):
        seen = 0

        def offer(self, req: ShoppingRequest, inv: InventoryView) -> tuple[Offer, ...]:
            self.seen += 1
            return super().offer(req, inv) if self.seen % 7 else ()

    with pytest.raises(ContractViolation, match="different decisions"):
        check_policy(Moody(), SCENARIO)


def test_wrong_costs_are_caught() -> None:
    class Free:
        def cost(self, t: int, remaining: Mapping[str, int], use: Mapping[str, int]) -> float:
            return 0.0

    with pytest.raises(ContractViolation, match="do not exist"):
        check_cost_provider(Free(), SCENARIO)
    negative = {r: np.full((SCENARIO.periods, c + 1), -1.0) for r, c in SCENARIO.capacity.items()}
    for array in negative.values():
        array[:, 0] = np.inf
    with pytest.raises(ContractViolation, match="cost -"):
        check_cost_provider(BidPriceTable(negative, "x"), SCENARIO)


def test_scenario_type_is_public() -> None:
    assert isinstance(SCENARIO, Scenario)
