"""Command line entry point: ``uv run strawdome --help``."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from strawdome.scenario import generate_dataset, generate_scenario, write_dataset


def _load_classifier(path: Path):
    from strawdome.classification.classifier import load_model, make_dataset, save_model, train

    if path.exists():
        return load_model(path)
    print(f"{path} not found; training quick demo classifier...")
    features, labels = make_dataset(20, np.random.default_rng(2026), n_jobs=1)
    model = train(features, labels)
    save_model(model, path)
    return model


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

    sim = sub.add_parser("simulate", help="run closed-loop defense simulation and plot in 3D")
    sim.add_argument("--seed", type=int, default=7)
    sim.add_argument("--radar-seed", type=int, default=17)
    sim.add_argument("--model", type=Path, default=Path("models/classifier.joblib"))
    sim.add_argument("--animate", action="store_true", help="play back the simulation in 3D")
    sim.add_argument("--speed", type=float, default=5.0, help="playback speed multiplier")
    sim.add_argument(
        "--save", type=Path, help="write an image or animation instead of opening a window"
    )

    live = sub.add_parser("live", help="run the closed-loop defense in real time")
    live.add_argument("--seed", type=int, default=0)
    live.add_argument("--seconds", type=float, default=600.0, help="simulated seconds limit")
    live.add_argument("--speed", type=float, default=1.0, help="sim speed multiplier")
    live.add_argument("--dt", type=float, default=0.05)
    live.add_argument("--scan-period", type=float, default=0.5)
    live.add_argument("--radar-seed", type=int, default=0)
    live.add_argument("--model", type=Path, default=Path("models/classifier.joblib"))
    live.add_argument(
        "--view",
        choices=("none", "rerun"),
        default="none",
        help="visualize the live world in 3D (requires the rerun extra)",
    )
    live.add_argument(
        "--rrd", type=Path, help="write a Rerun .rrd recording instead of spawning a viewer"
    )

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
    elif args.command == "simulate":
        from strawdome.pipeline import run_simulation
        from strawdome.plot import animate_simulation, plot_simulation
        from strawdome.scenario import ScenarioConfig

        model = _load_classifier(args.model)

        sc = generate_scenario(
            0,
            np.random.default_rng(args.seed),
            ScenarioConfig(salvo_size=(4, 7), p_aim_at_zone=0.8),
        )
        result = run_simulation(sc, model, radar_rng=np.random.default_rng(args.radar_seed))
        hits = sum(e.hit for e in result.events)
        misses = sum(not e.hit for e in result.events)
        print(f"shots: {len(result.commands)}, hits: {hits}, misses: {misses}")
        for rec in sc.threats:
            status = (
                "HIT"
                if rec.target_id in result.intercepted_ids
                else (f"IMPACT ({rec.hit_zone})" if rec.hit_zone else "safe")
            )
            print(f"  #{rec.target_id} {rec.threat.kind:15s} -> {status}")
        for ev in result.events:
            outcome = "hit" if ev.hit else "miss"
            print(
                f"  shot {ev.shot_id} vs #{ev.target_id}: {outcome} at t={ev.time:.1f} s, "
                f"miss distance {ev.min_distance:.0f} m"
            )
        if args.animate:
            animate_simulation(result, speed=args.speed, save=args.save)
        else:
            plot_simulation(result, save=args.save)
    elif args.command == "live":
        from dataclasses import replace

        from strawdome.pipeline import DEFAULT_RADAR, DefenseLoop
        from strawdome.runtime import LiveSession
        from strawdome.scenario import ScenarioConfig, generate_scenario_setup
        from strawdome.world import World, WorldSnapshot

        if args.scan_period <= 0.0:
            parser.error("--scan-period must be positive")
        if args.rrd is not None and args.view != "rerun":
            parser.error("--rrd requires --view rerun")
        setup = generate_scenario_setup(
            0,
            np.random.default_rng(args.seed),
            ScenarioConfig(salvo_size=(4, 7), salvo_duration=5.0, p_aim_at_zone=0.8),
        )
        defense = DefenseLoop(
            setup,
            _load_classifier(args.model),
            radar_rng=np.random.default_rng(args.radar_seed),
            radar_config=replace(DEFAULT_RADAR, scan_period=args.scan_period),
        )
        session = LiveSession.from_setup(
            setup,
            kill_radius=defense.interceptor_config.kill_radius,
            dt=args.dt,
            t_max=args.seconds,
        )

        def observe(world: World, snapshot: WorldSnapshot) -> None:
            seen, shots = defense.detections, len(defense.commands)
            defense(world, snapshot)
            for cmd in defense.commands[shots:]:
                print(f"t={snapshot.t:6.2f} s  shot {cmd.strzal_id} -> #{cmd.cel_id}")
            if defense.detections != seen:
                print(
                    f"t={snapshot.t:6.2f} s  active={len(snapshot.threat_states)}  "
                    f"detections={defense.detections - seen}"
                )

        if args.view == "rerun":
            from strawdome.rerun_view import RerunView

            try:
                view = RerunView(
                    session,
                    zones=setup.config.zones,
                    speed=args.speed,
                    on_tick=observe,
                    save_path=args.rrd,
                )
            except ImportError as exc:
                parser.error(str(exc))
            defense.on_scan = view.log_scan
            defense.on_predict = view.log_predictions
            view.run()
        else:
            session.run(speed=args.speed, on_tick=observe)
        defense.finish(session.world)
        print(
            f"finished at t={session.t:.2f} s: {len(defense.commands)} shots, "
            f"{defense.detections} detections, {len(session.world.timeline)} world events"
        )
