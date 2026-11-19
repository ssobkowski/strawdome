"""Command line entry point: ``uv run strawdome --help``."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from strawdome.scenario import generate_dataset, generate_scenario, write_dataset


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="strawdome")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="generate a synthetic dataset")
    gen.add_argument("-n", type=int, default=100, help="number of scenarios")
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--out", type=Path, default=Path("data"))

    plot = sub.add_parser("plot", help="simulate one scenario and plot it in 3D")
    plot.add_argument("--seed", type=int, default=0)
    plot.add_argument("--save", type=Path, help="write an image instead of opening a window")
    plot.add_argument("--target", type=int, help="plot forces of one ballistic threat by id")

    args = parser.parse_args(argv)
    if args.command == "generate":
        scenarios = generate_dataset(args.n, seed=args.seed)
        write_dataset(scenarios, args.out)
        records = [r for sc in scenarios for r in sc.threats]
        kinds = Counter(r.threat.kind for r in records)
        n_threat = sum(r.is_threat for r in records)
        print(f"wrote {len(scenarios)} scenarios, {len(records)} objects")
        print(f"  kinds: {dict(kinds)}")
        print(f"  {n_threat} land in a protected zone, {len(records) - n_threat} do not")
        print(f"  -> {args.out}/")
    elif args.command == "plot":
        from strawdome.plot import plot_scenario, plot_threat
        from strawdome.threats import Ballistic

        sc = generate_scenario(0, np.random.default_rng(args.seed))
        if args.target is None:
            plot_scenario(sc, save=args.save)
            return
        for r in sc.threats:
            print(f"  #{r.target_id} {r.threat.kind}")
        if not 0 <= args.target < len(sc.threats):
            parser.error(f"--target must be 0..{len(sc.threats) - 1}")
        threat = sc.threats[args.target].threat
        if not isinstance(threat, Ballistic):
            parser.error(f"#{args.target} is {threat.kind}, not mortar/rocket")
        plot_threat(threat, save=args.save)
