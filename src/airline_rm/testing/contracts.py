"""Checks that other packages can run against their own policies and cost providers."""

from airline_rm.api.errors import AirlineRMError
from airline_rm.api.protocols import OpportunityCostProvider, SellerPolicy
from airline_rm.api.scenario import Scenario
from airline_rm.sim.engine import simulate


class ContractViolation(AirlineRMError, AssertionError):
    """An implementation does not keep the promises of the interface."""


def check_policy(policy: SellerPolicy, scenario: Scenario, *, seed: int = 0) -> None:
    """Run a policy and verify that it is repeatable and only makes offers that can be honoured.

    The simulator itself refuses unknown products, bad prices and offers that do not fit, and
    its ledger proves that seats and money are conserved.
    """
    if not isinstance(policy, SellerPolicy):
        raise ContractViolation("a policy needs reset, offer and observe")
    runs = [
        simulate(scenario, {"candidate": policy}, n_departures=5, seed=seed, keep_events=True)
        for _ in range(2)
    ]
    if runs[0].events != runs[1].events:
        raise ContractViolation(
            "the same seed gave different decisions: reset must clear all state"
        )


def check_cost_provider(provider: OpportunityCostProvider, scenario: Scenario) -> None:
    """Costs are never negative or NaN, and infinite exactly when the seats do not exist."""
    if not isinstance(provider, OpportunityCostProvider):
        raise ContractViolation("a cost provider needs a cost method")
    full = dict(scenario.capacity)
    views = [full, {r: min(1, c) for r, c in full.items()}, dict.fromkeys(full, 0)]
    for t in (0, scenario.periods // 2, scenario.periods - 1):
        for remaining in views:
            for product in scenario.products:
                cost = provider.cost(t, remaining, product.resource_use)
                feasible = all(remaining[r] >= u for r, u in product.resource_use.items())
                if not cost >= 0:
                    raise ContractViolation(f"cost {cost} for {product.product_id} at {t}")
                if (cost == float("inf")) == feasible:
                    raise ContractViolation(
                        f"{product.product_id} at {t} with {remaining}: cost {cost}, "
                        f"but the seats {'exist' if feasible else 'do not exist'}"
                    )
