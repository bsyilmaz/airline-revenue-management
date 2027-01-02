"""Command line entry point."""

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path

from airline_rm.bench import EXPERIMENTS, to_markdown
from airline_rm.bench_estimators import estimator_markdown, run_unconstrain
from airline_rm.bench_loop import loop_markdown, run_loop
from airline_rm.bench_overbook import overbook_markdown, run_overbook


def _clean(value: object) -> object:
    """JSON has no NaN."""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="airline-rm")
    commands = parser.add_subparsers(dest="command", required=True)
    bench = commands.add_parser("bench", help="run a reproducible experiment")
    bench.add_argument(
        "experiment", choices=sorted([*EXPERIMENTS, "unconstrain", "overbook", "loop", "spiral"])
    )
    bench.add_argument("--departures", type=int, default=4000)
    bench.add_argument("--seed", type=int, default=20270101)
    bench.add_argument("--out", type=Path, default=Path("benchmarks/results"))
    args = parser.parse_args(argv)
    if args.experiment == "unconstrain":
        estimators = run_unconstrain(seed=args.seed)
        content, table = estimators.as_dict(), estimator_markdown(estimators)
    elif args.experiment == "overbook":
        overbooking = run_overbook(args.seed)
        content, table = overbooking.as_dict(), overbook_markdown(overbooking)
    elif args.experiment in ("loop", "spiral"):
        loop = run_loop(args.seed, flexible_share=0.5 if args.experiment == "spiral" else 0.0)
        content, table = loop.as_dict(), loop_markdown(loop)
    else:
        report = EXPERIMENTS[args.experiment].run(args.departures, args.seed)
        content, table = report.as_dict(), to_markdown(report)
    args.out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(_clean(content), indent=2, allow_nan=False)
    (args.out / f"{args.experiment}.json").write_text(
        payload + "\n", encoding="utf-8", newline="\n"
    )
    (args.out / f"{args.experiment}.md").write_text(table, encoding="utf-8", newline="\n")
    print(table)
    return 0
