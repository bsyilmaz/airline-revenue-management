# Progress

## Done
- Public types, protocols, scenarios with content hash, bid-price tables
- Reference simulator with common random numbers and a self-checking ledger
- One leg: FCFS, fixed partition, Littlewood, EMSR-a, EMSR-b, exact dynamic program, hindsight bound
- Small networks: exact dynamic program, linear program with seat values, decomposition by leg
- Bounds ordering tested on random networks
- Policies that plan with a wrong forecast
- Re-solved bid prices and probabilistic allocation
- Poisson EM, normal EM and exposure estimates of censored demand
- Static overbooking level, checked against direct enumeration
- Bid-price tables saved with schema version and scenario hash
- Fast single-leg engine, identical to the reference on every tested departure
- Cancellations, no-shows, refunds and denied boarding
- Booking limits for reservation systems, contract checks for other packages
- Experiments `s1`, `s3`, `forecast`, `unconstrain`, `overbook`, `loop` and `spiral`
- Customers who buy down, and overbooking as a dynamic program

## Measured
See `benchmarks/results/`. Working hypotheses so far:
- "Control gains vanish when demand is slack": false at factor 0.8, where demand still exceeds capacity; true at 0.5.
- "Decomposition beats fixed bid prices and has a tighter bound": bound true in every row; revenue true at 0.8 and 1.2, **false at 1.6**, where fixed bid prices earn slightly more.
- "The tie explains the weak fixed bid prices at 1.2": supported. Allocation and re-solving both repair it.
- "With known open intervals, the exposure estimator has no larger error than EM": held in all three settings.
- "Without unconstraining, a repeated forecast loop drifts downward": **not supported**. The forecast drops once and then stays; revenue loses about half a percent. **Supported once half the customers buy down**: revenue falls from 88% to 75% of the reference.
- "The static overbooking rule finds the best level": false, it is too cautious because it ignores cancellations.

## Next
1. Choice-based dynamic program that expects customers to buy down
2. Forecasts that separate switching from real low-fare demand
3. API service and analyst screen
4. Freeze the public interface (v0.9)

## Open problems
- Networks still use the slow reference engine: `s3` takes a few minutes.
- Poisson EM can report absurd demand for a class that was open only for a moment. The loop caps forecasts at a full flight; the estimator itself gives no warning.
