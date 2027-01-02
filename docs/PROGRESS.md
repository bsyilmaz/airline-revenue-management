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
- Experiments `s1`, `s3`, `forecast` and `unconstrain`

## Measured
See `benchmarks/results/`. Working hypotheses so far:
- "Control gains vanish when demand is slack": false at factor 0.8, where demand still exceeds capacity; true at 0.5.
- "Decomposition beats fixed bid prices and has a tighter bound": bound true in every row; revenue true at 0.8 and 1.2, **false at 1.6**, where fixed bid prices earn slightly more.
- "The tie explains the weak fixed bid prices at 1.2": supported. Allocation and re-solving both repair it.
- "With known open intervals, the exposure estimator has no larger error than EM": held in all three settings.

## Next
1. Cancellations and no-shows in the simulator, then test the static overbooking level in it
2. Forecast loop over many departures: estimate, control, observe censored sales, repeat (spiral-down)
3. Fast engine with a path-by-path equivalence test
4. Freeze the public interface (v0.9)

## Open problems
- The reference engine is slow: the full `s1` run took five minutes on a busy machine. Profiling shows no single hot spot, only Python overhead per request, so this waits for the fast engine.
