# Progress

## Done
- Public types, protocols, scenarios with content hash, bid-price tables
- Reference simulator with common random numbers and a self-checking ledger
- One leg: FCFS, fixed partition, Littlewood, EMSR-a, EMSR-b, exact dynamic program, hindsight bound
- Small networks: exact dynamic program, linear program with seat values, decomposition by leg
- Bounds ordering tested on random networks
- Policies that plan with a wrong forecast
- Experiments `s1`, `s3` and `forecast`

## Measured
See `benchmarks/results/`. Working hypotheses so far:
- "Control gains vanish when demand is slack": false at factor 0.8, where demand still exceeds capacity; true at 0.5.
- "Decomposition beats fixed bid prices and has a tighter bound": bound true in every row; revenue true at 0.8 and 1.2, **false at 1.6**, where fixed bid prices earn slightly more.

## Next
1. Re-solve bid prices during the season, which should repair the tie at demand 1.2
2. Unconstraining: normal EM, Poisson EM, exposure estimator
3. Static overbooking with cancellations and no-shows
4. Save and load bid-price tables with metadata
5. Fast engine

## Open problems
- The reference engine is slow: the full `s1` run took five minutes on a busy machine. Profiling shows no single hot spot, only Python overhead per request, so this waits for the fast engine.
