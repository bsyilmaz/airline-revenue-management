# ADR-002: At most one event per period

**Status:** accepted

## Context
If the simulator draws Poisson arrivals while the dynamic program assumes one request per period, "optimal" is only approximately optimal and gaps cannot be interpreted.

## Decision
The exact mode draws at most one request per period: product `j` with probability `lambda[t, j]`, nothing otherwise. The same numbers enter the dynamic program. Scenarios with `sum_j lambda[t, j] > 1` are rejected and the error suggests a longer horizon.

A Poisson mode may be added, but the word *optimal* is reserved for the exact mode.

## Consequences
Per-product request counts are sums of independent Bernoulli variables, so their variance is slightly below Poisson. Policies that assume Poisson demand are therefore mildly misspecified, which is stated with the results.
