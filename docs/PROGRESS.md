# Progress

## Done
- Public types, protocols, scenarios with content hash
- Reference simulator with common random numbers and a self-checking ledger
- FCFS, Littlewood, EMSR-b (static and updated), exact single-leg dynamic program
- Hindsight bound, paired intervals, `airline-rm bench s1`

## Measured
See `benchmarks/results/s1.md`. The working hypothesis that control gains vanish at demand factor 0.8 did **not** hold: expected demand still exceeds capacity there.

## Next
1. EMSR-a and a fixed-partition baseline
2. Add a factor below 0.65 so that at least one row has slack capacity
3. Forecast-error ablation for EMSR-b and the dynamic program
4. Two-leg scenario S3, DLP with HiGHS duals, bounds ordering test

## Open problems
- The reference engine needs about a minute for the full S1 table; the fast engine is planned for day 11.
