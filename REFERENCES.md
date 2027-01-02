# References

Where the ideas come from and which file uses them. Several papers were read as abstracts only; the formulas were then derived independently and are tested against enumeration or simulation, not against numbers from the papers. Nothing here reproduces a published result.

| Idea | Source | Used in |
|---|---|---|
| Two-class rule | Littlewood (1972, reprinted 2005), *Journal of Revenue and Pricing Management*. [doi](https://doi.org/10.1057/palgrave.rpm.5170134) | `control/emsr.py` |
| Expected marginal seat revenue | Belobaba (1989), *Operations Research*. [doi](https://doi.org/10.1287/opre.37.2.183) | `control/emsr.py` |
| Dynamic program for one leg | Lee, Hersh (1993), *Transportation Science*. [doi](https://doi.org/10.1287/trsc.27.3.252) | `control/dp_leg.py` |
| Bid prices and their limits | Talluri, van Ryzin (1998), *Management Science*. [doi](https://doi.org/10.1287/mnsc.44.11.1577) | `control/dlp.py`, `api/tables.py` |
| Re-solving and the order of bounds | Bumpensanti, Wang (2020), *Management Science*. [doi](https://doi.org/10.1287/mnsc.2019.3365) | `control/resolve.py`, bounds tests |
| Comparison of unconstraining methods | Weatherford, Pölt (2002), *Journal of Revenue and Pricing Management*. [doi](https://doi.org/10.1057/palgrave.rpm.5170027) | `estimate/` |
| Demand when customers substitute | Vulcano, van Ryzin, Ratliff (2012), *Operations Research*. [doi](https://doi.org/10.1287/opre.1110.1012) | context for the buy-down experiment |
| Overbooking with cancellations and no-shows | Subramanian, Stidham, Lautenbacher (1999), *Transportation Science*. [doi](https://doi.org/10.1287/trsc.33.2.147) | `overbook/dynamic.py` |

The exposure estimator, the probabilistic allocation rule and the decomposition bound are textbook arguments written out for this model; `tests/` holds the checks.

## Data

None. All demand is synthetic and no external data set is included.
