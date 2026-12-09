"""Run with ``uv run python examples/predictor.py --kind rocket_short --seed 3``."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from strawdome.prediction.ekf import ekf_config_for_kind, track_ekf
from strawdome.prediction.predictor import predict
from strawdome.radar import measure_trajectory, track_trajectory
from strawdome.scenario import DEFAULT_ZONES
from strawdome.threats import PRESETS, make_threat


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--kind",
        default="mortar",
        choices=list(PRESETS),
    )
    parser.add_argument("--wind", type=float, nargs=2, default=(0.0, 0.0), metavar=("WX", "WY"))
    parser.add_argument("--filter", default="ekf", choices=["ekf", "radar"])
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    zone = DEFAULT_ZONES[0]
    aim = np.array([zone.center[0], zone.center[1], 0.0])
    wind = np.array([*args.wind, 0.0])
    trajectory = make_threat(args.kind, rng, aim_point=aim, launch_time=5.0, wind=wind).fly()
    if args.filter == "ekf":
        config = ekf_config_for_kind(
            args.kind, wind=(float(wind[0]), float(wind[1]), float(wind[2]))
        )
        estimates = list(track_ekf(measure_trajectory(trajectory, rng), config))
    else:
        estimates = list(track_trajectory(trajectory, rng))
    predictions = [
        predict(e, DEFAULT_ZONES, history=estimates[: i + 1]) for i, e in enumerate(estimates)
    ]

    true_zone = next((z.name for z in DEFAULT_ZONES if z.contains(trajectory.impact_point)), None)
    print(f"{args.kind}: true impact {trajectory.impact_point[:2].round(0)} zone={true_zone}")
    print(f"{'t [s]':>7} {'impact err [m]':>15} {'time err [s]':>13} predicted zone")
    errors = []
    for e, p in zip(estimates, predictions, strict=True):
        err = float(np.linalg.norm(p.impact_point[:2] - trajectory.impact_point[:2]))
        errors.append(err)
        if len(errors) % 5 == 1:
            dt_err = p.impact_time - trajectory.impact_time
            print(f"{e.t:7.1f} {err:15.0f} {dt_err:13.2f} {p.zone}")

    fig = plt.figure(figsize=(13, 6))
    ax = fig.add_subplot(1, 2, 1, projection="3d", computed_zorder=False)
    km = 1e-3
    est_pos = np.array([e.state[:3] for e in estimates]) * km
    ax.scatter(*est_pos.T, s=6, color="tab:orange", label="radar estimates")
    colors = ["tab:blue", "tab:red", "tab:purple", "tab:cyan", "tab:brown"]
    for color, i in zip(colors, np.linspace(0, len(predictions) - 1, 5, dtype=int), strict=True):
        path = predictions[i].path.pos * km
        ax.plot(*path.T, "--", lw=1.5, alpha=0.7, color=color, label=f"prediction at t={estimates[i].t:.0f}s")
        ax.scatter(*path[0], marker="o", s=40, color=color)
        ax.scatter(*path[-1], marker="x", s=70, color=color)
    ax.plot(*(trajectory.pos * km).T, color="black", lw=1.2, zorder=10, label="true path")
    theta = np.linspace(0, 2 * np.pi, 100)
    ax.plot(
        (zone.center[0] + zone.radius * np.sin(theta)) * km,
        (zone.center[1] + zone.radius * np.cos(theta)) * km,
        0,
        color="tab:green",
    )
    ax.set_xlabel("east [km]")
    ax.set_ylabel("north [km]")
    ax.set_zlabel("up [km]")
    ax.legend(fontsize="small")

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot([e.t for e in estimates], errors)
    ax2.set_xlabel("time of estimate [s]")
    ax2.set_ylabel("predicted impact error [m]")
    ax2.set_yscale("log")
    ax2.grid(True, alpha=0.3)
    ax2.set_title("impact prediction error vs time")

    if args.save:
        fig.savefig(args.save, dpi=120, bbox_inches="tight")
        print(f"saved {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
