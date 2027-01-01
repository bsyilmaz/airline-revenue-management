"""Command line entry point."""

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path

from airline_rm.bench import run_s1, to_markdown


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
    bench.add_argument("experiment", choices=["s1"])
    bench.add_argument("--departures", type=int, default=4000)
    bench.add_argument("--seed", type=int, default=20270101)
    bench.add_argument("--out", type=Path, default=Path("benchmarks/results"))
    args = parser.parse_args(argv)
    report = run_s1(args.departures, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(_clean(report.as_dict()), indent=2, allow_nan=False)
    (args.out / "s1.json").write_text(payload + "\n", encoding="utf-8", newline="\n")
    table = to_markdown(report)
    (args.out / "s1.md").write_text(table, encoding="utf-8", newline="\n")
    print(table)
    return 0
