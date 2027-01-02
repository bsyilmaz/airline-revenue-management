# Public interface

Everything under `airline_rm.api` and `airline_rm.testing` is meant for other packages. It is **not stable yet**: version 0.9 will freeze it, and from 1.0 on a breaking change needs a new major version.

| Need | Use |
|---|---|
| Describe flights, products and demand | `api.scenario.Scenario`, `Product` |
| Decide what to offer | implement `api.protocols.SellerPolicy` |
| Get the value of a seat | `api.tables.BidPriceTable` or any `OpportunityCostProvider` |
| Simulate | `sim.engine.simulate` |
| Hand limits to a reservation system | `api.controls.BookingControls` |
| Test your own implementation | `testing.contracts.check_policy`, `check_cost_provider` |

## Rules for policies

- `reset` is called before every departure and must clear all state. Randomness may only come from the generator passed to it.
- `offer` sees the public request and the seats left to sell. It never sees which product the customer wants.
- An offer may carry any positive price. The simulator refuses offers that do not fit.
- With overbooking, "seats left" counts authorised seats, which can exceed the physical ones.

## Rules for cost providers

`cost(t, remaining, resource_use)` is the value lost by selling those seats in period `t`. It is never negative, and infinite exactly when the seats do not exist. See [ADR-001](adr/001-time-and-bid-price-indexing.md) for the indexing.

## Example

```python
import numpy as np
from airline_rm.api.tables import BidPriceTable
from airline_rm.control.cost_policy import CostPolicy
from airline_rm.control.dp_leg import solve_leg
from airline_rm.demand.reference import s1_single_leg
from airline_rm.sim.engine import simulate

flight = s1_single_leg(1.2)
table = BidPriceTable({"LEG": solve_leg(flight).bid_price}, flight.scenario_hash)
result = simulate(flight, {"me": CostPolicy(table)}, n_departures=100, seed=1)
print(result.revenue.mean())
```
