# ADR-001: Time and bid-price indexing

**Status:** accepted

## Context
An off-by-one between `V_t` and `V_{t+1}` is the easiest way to get a plausible but wrong bid price. Other packages will read our tables, so the convention must be fixed first.

## Decision
- Periods are `t = 0..T-1`. Period `0` is the start of sales. Departure happens after period `T-1`.
- `V_t(x)` is the expected revenue from period `t` onward with `x` seats left, before the event of period `t`.
- `bp[t, x] = V_{t+1}(x) - V_{t+1}(x-1)` for `x >= 1`, and `bp[t, 0] = +inf`. It is the cost of selling one seat in period `t` when `x` seats remain before the sale.
- A request is accepted when its revenue is greater than **or equal to** the cost.

## Consequences
Tables have shape `[T, C+1]`, while the value function has shape `[T+1, C+1]`. A hand-computed two-class test guards the indexing.
