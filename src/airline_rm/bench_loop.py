"""What happens when forecasts are learned from sales that the forecasts themselves limited."""

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np

from airline_rm.api.scenario import FloatArray, Scenario
from airline_rm.control.dp_leg import solve_leg
from airline_rm.control.emsr_policy import EMSRbPolicy
from airline_rm.demand.latent import IntArray, departure_rng, draw_arrivals
from airline_rm.demand.reference import s1_single_leg
from airline_rm.estimate.em import EstimationError, em_poisson
from airline_rm.estimate.exposure import exposure_estimate

METHODS = ("Average of sales", "Poisson EM", "Exposure", "True demand")
CYCLES = 20
DEPARTURES_PER_CYCLE = 10
WINDOW = 30
HISTORIES = 60
UPDATES = 20


@dataclass(frozen=True, slots=True)
class LoopRow:
    method: str
    cycle: int
    share_of_optimum: float
    low: float
    high: float
    forecast_top: float
    forecast_all: float


@dataclass(frozen=True, slots=True)
class LoopReport:
    experiment: str
    seed: int
    histories: int
    flexible_share: float
    true_top: float
    true_all: float
    rows: tuple[LoopRow, ...]

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def fly(
    scenario: Scenario,
    needed: IntArray,
    rng: np.random.Generator,
    flexible_share: float = 0.0,
) -> tuple[float, FloatArray, FloatArray]:
    """One departure: revenue, sales per class, and share of demand each class was open for.

    A flexible customer buys the cheapest open class that costs no more than the wanted one.
    Products must be ordered from the highest to the lowest fare.
    """
    periods, products = draw_arrivals(scenario, rng)
    fares = [p.fare for p in scenario.products]
    flexible = rng.random(periods.size) < flexible_share if flexible_share else None
    seats_at = np.empty(scenario.periods, dtype=np.int64)
    seats = next(iter(scenario.capacity.values()))
    sales = np.zeros(len(fares))
    revenue, start = 0.0, 0
    for i, (t, j) in enumerate(zip(periods.tolist(), products.tolist(), strict=True)):
        if seats >= needed[t, j]:
            if flexible is not None and flexible[i]:
                while j + 1 < len(fares) and seats >= needed[t, j + 1]:
                    j += 1
            seats_at[start : t + 1] = seats
            start = t + 1
            seats -= 1
            sales[j] += 1
            revenue += fares[j]
    seats_at[start:] = seats
    is_open = seats_at[:, None] >= needed
    share = (scenario.rates * is_open).sum(axis=0) / scenario.remaining_demand[0]
    return revenue, sales, np.minimum(share, 1.0)


def estimate(method: str, sales: FloatArray, share: FloatArray, previous: float) -> float:
    """New mean demand of one class, or the previous one when the data do not identify it."""
    try:
        if method == "Average of sales":
            return float(sales.mean())
        if method == "Exposure":
            return exposure_estimate(sales, share).mean
        return em_poisson(sales, share < 1 - 1e-9).mean
    except EstimationError:
        return previous


def _history(
    method: str, history: int, seed: int, cycles: int, flexible_share: float
) -> tuple[FloatArray, FloatArray]:
    """Revenue per cycle and forecast per cycle and class for one simulated airline."""
    scenario = s1_single_leg(1.2)
    truth = scenario.remaining_demand[0]
    # A class that was open for a moment can suggest absurd demand. More than a full flight of
    # one class changes no decision, so forecasts stop there. True demand is below it.
    seats = next(iter(scenario.capacity.values()))
    # Everyone starts from the same forecast, which is wrong by up to 20% per class.
    start = departure_rng(seed, history, 7).uniform(0.8, 1.2, truth.size)
    forecast = truth * (1.0 if method == "True demand" else start)
    revenue = np.zeros(cycles)
    forecasts = np.zeros((cycles, truth.size))
    sales: list[FloatArray] = []
    shares: list[FloatArray] = []
    for cycle in range(cycles):
        forecasts[cycle] = forecast
        believed = scenario.with_means(forecast)
        needed = EMSRbPolicy(scenario, UPDATES, forecast=believed).seats_needed(scenario)
        for d in range(DEPARTURES_PER_CYCLE):
            number = history * cycles * DEPARTURES_PER_CYCLE + cycle * DEPARTURES_PER_CYCLE + d
            earned, sold, share = fly(
                scenario, needed, departure_rng(seed, number, 0), flexible_share
            )
            revenue[cycle] += earned / DEPARTURES_PER_CYCLE
            sales.append(sold)
            shares.append(share)
        if method != "True demand":
            recent_sales = np.array(sales[-WINDOW:])
            recent_shares = np.array(shares[-WINDOW:])
            estimates = [
                estimate(method, recent_sales[:, j], recent_shares[:, j], forecast[j])
                for j in range(truth.size)
            ]
            forecast = np.clip(estimates, 0.01, seats)
    return revenue, forecasts


def _task(args: tuple[str, int, int, int, float]) -> tuple[FloatArray, FloatArray]:
    return _history(*args)


def run_loop(
    seed: int, histories: int = HISTORIES, cycles: int = CYCLES, flexible_share: float = 0.0
) -> LoopReport:
    scenario = s1_single_leg(1.2)
    optimum = solve_leg(scenario).expected_revenue
    tasks = [(m, h, seed, cycles, flexible_share) for m in METHODS for h in range(histories)]
    with ProcessPoolExecutor(os.cpu_count() or 1) as pool:
        results = list(pool.map(_task, tasks, chunksize=5))
    rows = []
    shown = sorted({0, 1, 4, 9, cycles - 1} & set(range(cycles)))
    for i, method in enumerate(METHODS):
        part = results[i * histories : (i + 1) * histories]
        revenue = np.array([r for r, _ in part]) / optimum
        forecasts = np.array([f for _, f in part])
        for cycle in shown:
            values = revenue[:, cycle]
            margin = 1.96 * float(values.std(ddof=1)) / np.sqrt(histories)
            mean = float(values.mean())
            rows.append(
                LoopRow(
                    method,
                    cycle + 1,
                    mean,
                    mean - margin,
                    mean + margin,
                    float(forecasts[:, cycle, 0].mean()),
                    float(forecasts[:, cycle].sum(axis=1).mean()),
                )
            )
    truth = scenario.remaining_demand[0]
    name = "spiral" if flexible_share else "loop"
    return LoopReport(
        name, seed, histories, flexible_share, float(truth[0]), float(truth.sum()), tuple(rows)
    )


def loop_markdown(report: LoopReport) -> str:
    lines = [
        f"<!-- generated by `airline-rm bench {report.experiment}`; do not edit -->",
        f"Seed {report.seed}, {report.histories} independent histories, "
        f"{DEPARTURES_PER_CYCLE} departures per cycle, forecast from the last {WINDOW}. "
        f"True demand: {report.true_top:g} for the highest class, {report.true_all:g} in total. "
        f"{100 * report.flexible_share:.0f}% of customers buy the cheapest open class they can.",
        "",
        "| Forecast from | Cycle | Share of exact optimum (95% CI) | Forecast, highest class "
        "| Forecast, total |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {r.method} | {r.cycle} | {100 * r.share_of_optimum:.1f}% "
        f"({100 * r.low:.1f}%, {100 * r.high:.1f}%) | {r.forecast_top:.1f} "
        f"| {r.forecast_all:.0f} |"
        for r in report.rows
    ]
    return "\n".join(lines) + "\n"
