"""Run with ``uv run python examples/scenario_tracking.py``."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from strawdome.classification.classifier import load_model
from strawdome.pipeline import track_scenario
from strawdome.radar import RadarConfig
from strawdome.scenario import generate_scenario, ScenarioConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--radar-seed", type=int, default=4)
    parser.add_argument("--max-range", type=float, default=30_000.0)
    parser.add_argument("--detection-probability", type=float, default=0.9)
    parser.add_argument("--model", type=Path, default=Path("models/classifier.joblib"))
    parser.add_argument("--salvo-size", type=int, nargs=2, default=(3, 7), metavar=("MIN", "MAX"))
    args = parser.parse_args()

    if not args.model.exists():
        parser.error(f"{args.model} not found, run examples/classifier.py first")
    model = load_model(args.model)
    scenario_config = ScenarioConfig(
        salvo_size = args.salvo_size
    ) 
    radar_config = RadarConfig(
        max_range=args.max_range, detection_probability=args.detection_probability
    )
    scenario = generate_scenario(0, np.random.default_rng(args.seed), config=scenario_config)
    tracks = track_scenario(scenario, model, np.random.default_rng(args.radar_seed), radar_config)

    print(f"{'id':>3} {'true kind':>15} {'classified':>15} {'p':>5} {'len':>5}"
          f" {'true zone':>11} {'pred zone':>11} {'impact err [m]':>15}")
    for record in scenario.threats:
        track = tracks.get(record.target_id)
        if track is None:
            print(f"{record.target_id:>3} {record.threat.kind:>15} {'not tracked':>15}")
            continue
        final = track.predictions[-1]
        err = np.linalg.norm(final.impact_point[:2] - record.trajectory.impact_point[:2])
        print(
            f"{record.target_id:>3} {record.threat.kind:>15} {track.kind:>15}"
            f" {track.probabilities[track.kind]:5.2f} {len(track.measurements):>5}"
            f" {record.hit_zone!s:>11} {final.zone!s:>11} {err:15.0f}"
        )

    fig, (ax_map, ax_err) = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
    km = 1e-3
    theta = np.linspace(0, 2 * np.pi, 100)
    for zone in scenario.config.zones:
        ax_map.plot(
            (zone.center[0] + zone.radius * np.sin(theta)) * km,
            (zone.center[1] + zone.radius * np.cos(theta)) * km,
            color="tab:green",
        )
        ax_map.annotate(zone.name, np.array(zone.center) * km, color="tab:green", ha="center")
    if radar_config.max_range is not None:
        ax_map.plot(
            radar_config.max_range * np.sin(theta) * km,
            radar_config.max_range * np.cos(theta) * km,
            ":",
            color="0.6",
        )

    for record, color in zip(scenario.threats, plt.cm.tab10.colors, strict=False):
        label = f"#{record.target_id} {record.threat.kind}"
        ax_map.plot(*(record.trajectory.pos[:, :2] * km).T, color=color, lw=1, label=label)
        ax_map.scatter(*record.trajectory.impact_point[:2] * km, marker="x", s=60, color=color)
        track = tracks.get(record.target_id)
        if track is None:
            continue
        measured = np.array([m.position for m in track.measurements]) * km
        ax_map.scatter(measured[:, 0], measured[:, 1], s=3, color=color, alpha=0.4)
        impact = track.predictions[-1].impact_point[:2] * km
        ax_map.scatter(*impact, marker="o", s=60, facecolors="none", edgecolors=color)
        errors = [
            np.linalg.norm(p.impact_point[:2] - record.trajectory.impact_point[:2])
            for p in track.predictions
        ]
        ax_err.plot([e.t for e in track.estimates], errors, color=color, label=label)

    ax_map.set(xlabel="east [km]", ylabel="north [km]", aspect="equal")
    ax_map.set_title("true paths (x = true impact), measurements, final predicted impact (o)")
    ax_map.legend(fontsize="small")
    ax_err.set(xlabel="scenario time [s]", ylabel="predicted impact error [m]", yscale="log")
    ax_err.set_title("impact prediction error per track")
    ax_err.grid(True, alpha=0.3)
    if ax_err.lines:
        ax_err.legend(fontsize="small")
    plt.show()


if __name__ == "__main__":
    main()
