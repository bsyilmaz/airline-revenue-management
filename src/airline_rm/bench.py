"""Reproducible experiments. Every published number comes from here."""

import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

from airline_rm import __version__
from airline_rm.api.protocols import SellerPolicy
from airline_rm.api.scenario import Scenario
from airline_rm.api.tables import BidPriceTable
from airline_rm.bounds.single_leg import hindsight_revenue
from airline_rm.control.cost_policy import CostPolicy
from airline_rm.control.decomposition import decompose
from airline_rm.control.dlp import solve_dlp
from airline_rm.control.dp_leg import solve_leg
from airline_rm.control.dp_policy import DPPolicy
from airline_rm.control.emsr_policy import EMSRaPolicy, EMSRbPolicy
from airline_rm.control.fcfs import FCFS
from airline_rm.control.network_dp import ExactNetworkCost
from airline_rm.control.partition import PartitionPolicy
from airline_rm.control.resolve import AllocationPolicy, ResolvedBidPricePolicy
from airline_rm.demand.reference import s1_single_leg, s3_two_legs
from airline_rm.sim.engine import SimResult, simulate
from airline_rm.sim.engine_fast import simulate_thresholds
from airline_rm.stats.compare import paired_gain

S1_FACTORS = (0.5, 0.8, 1.0, 1.2, 1.5)
S3_FACTORS = (0.8, 1.2, 1.6)
FORECAST_RATIOS = (0.7, 0.85, 1.0, 1.15, 1.3)
FORECAST_DEMAND = 1.2


@dataclass(frozen=True, slots=True)
class Row:
    case: float
    policy: str
    mean_revenue: float
    gain: float
    gain_low: float
    gain_high: float
    share_of_optimum: float
    load_factor: float


@dataclass(frozen=True, slots=True)
class Report:
    experiment: str
    case_label: str
    version: str
    seed: int
    departures: int
    rows: tuple[Row, ...]

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _simulate(
    scenario: Scenario, name: str, policy: SellerPolicy, departures: int, seed: int
) -> SimResult:
    """Use the fast engine where it applies; tests prove that both engines agree."""
    if len(scenario.capacity) == 1 and isinstance(policy, FCFS | EMSRbPolicy | DPPolicy):
        return simulate_thresholds(scenario, name, policy, n_departures=departures, seed=seed)
    return simulate(scenario, {name: policy}, n_departures=departures, seed=seed)


def _measure(
    case: float,
    scenario: Scenario,
    policies: dict[str, SellerPolicy],
    optimum: float,
    departures: int,
    seed: int,
    bounds: dict[str, float],
) -> list[Row]:
    """Simulate FCFS and every given policy on the same customers."""
    base = _simulate(scenario, "FCFS", FCFS(), departures, seed)
    results = {"FCFS": base} | {
        name: _simulate(scenario, name, policy, departures, seed)
        for name, policy in policies.items()
    }
    rows = []
    for name, result in results.items():
        gain = paired_gain(result, base)
        mean = float(result.revenue.mean())
        share = mean / optimum
        rows.append(
            Row(case, name, mean, gain.estimate, gain.low, gain.high, share, result.load_factor)
        )
    nan = float("nan")
    for name, bound in bounds.items():
        gain_of_bound = bound / float(base.revenue.mean()) - 1
        rows.append(Row(case, name, bound, gain_of_bound, nan, nan, bound / optimum, nan))
    return rows


def _s1_rows(factor: float, departures: int, seed: int) -> list[Row]:
    scenario = s1_single_leg(factor)
    optimal = DPPolicy(scenario)
    policies: dict[str, SellerPolicy] = {
        "Fixed partition": PartitionPolicy(scenario),
        "EMSR-a, 20 updates": EMSRaPolicy(scenario, 20),
        "EMSR-b, set once": EMSRbPolicy(scenario, 1),
        "EMSR-b, 20 updates": EMSRbPolicy(scenario, 20),
        "Dynamic program": optimal,
    }
    bound = float(hindsight_revenue(scenario, n_departures=departures, seed=seed).mean())
    value = optimal.solution.expected_revenue
    bounds = {"Perfect hindsight (bound)": bound}
    return _measure(factor, scenario, policies, value, departures, seed, bounds)


def _s3_rows(factor: float, departures: int, seed: int) -> list[Row]:
    scenario = s3_two_legs(factor)
    exact = ExactNetworkCost(scenario)
    linear = solve_dlp(scenario)
    split = decompose(scenario, linear.duals)
    policies: dict[str, SellerPolicy] = {
        "Fixed bid prices (DLP)": CostPolicy(BidPriceTable.constant(scenario, linear.duals)),
        "Bid prices, 20 updates": ResolvedBidPricePolicy(scenario, 20),
        "Allocation, set once": AllocationPolicy(scenario, 1),
        "Allocation, 20 updates": AllocationPolicy(scenario, 20),
        "Decomposition by leg": CostPolicy(split.table),
        "Exact network program": CostPolicy(exact),
    }
    bounds = {"Decomposition (bound)": split.upper_bound, "Linear program (bound)": linear.value}
    return _measure(factor, scenario, policies, exact.expected_revenue, departures, seed, bounds)


def _forecast_rows(ratio: float, departures: int, seed: int) -> list[Row]:
    scenario = s1_single_leg(FORECAST_DEMAND)
    believed = scenario.with_demand(ratio)
    policies: dict[str, SellerPolicy] = {
        "EMSR-b, 20 updates": EMSRbPolicy(scenario, 20, forecast=believed),
        "Dynamic program": DPPolicy(scenario, forecast=believed),
    }
    value = solve_leg(scenario).expected_revenue
    return _measure(ratio, scenario, policies, value, departures, seed, {})


@dataclass(frozen=True, slots=True)
class Experiment:
    name: str
    case_label: str
    cases: tuple[float, ...]
    worker: Callable[[float, int, int], list[Row]]

    def run(self, departures: int, seed: int) -> Report:
        """One process per case; the result does not depend on the number of processes."""
        with ProcessPoolExecutor(min(len(self.cases), os.cpu_count() or 1)) as pool:
            jobs = [pool.submit(self.worker, case, departures, seed) for case in self.cases]
            rows = tuple(row for job in jobs for row in job.result())
        return Report(self.name, self.case_label, __version__, seed, departures, rows)


EXPERIMENTS = {
    e.name: e
    for e in (
        Experiment("s1", "Demand", S1_FACTORS, _s1_rows),
        Experiment("s3", "Demand", S3_FACTORS, _s3_rows),
        Experiment("forecast", "Forecast / truth", FORECAST_RATIOS, _forecast_rows),
    )
}


def _percent(x: float) -> str:
    return "n/a" if x != x else f"{100 * x:+.1f}%"


def to_markdown(report: Report) -> str:
    lines = [
        f"<!-- generated by `airline-rm bench {report.experiment}`; do not edit -->",
        f"Seed {report.seed}, {report.departures} departures per row, synthetic demand.",
        "",
        f"| {report.case_label} | Policy | Revenue vs FCFS (95% CI) | Share of exact optimum "
        "| Load factor |",
        "|---|---|---|---|---|",
    ]
    for r in report.rows:
        interval = ""
        if r.gain_low == r.gain_low:
            interval = f" ({_percent(r.gain_low)}, {_percent(r.gain_high)})"
        gain = "baseline" if r.policy == "FCFS" else _percent(r.gain) + interval
        load = "n/a" if r.load_factor != r.load_factor else f"{100 * r.load_factor:.1f}%"
        share = f"{100 * r.share_of_optimum:.1f}%"
        lines.append(f"| {r.case:g} | {r.policy} | {gain} | {share} | {load} |")
    return "\n".join(lines) + "\n"
