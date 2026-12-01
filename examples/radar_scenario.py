"""Run with ``uv run python examples/radar_scenario.py``."""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from strawdome.radar import Measurement, RadarConfig, scan_scenario
from strawdome.scenario import ScenarioConfig, generate_scenario


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect radar coverage and measurement error.")
    parser.add_argument("--seed", type=int, default=3, help="Scenario seed")
    parser.add_argument("--radar-seed", type=int, default=4, help="Detection and noise seed")
    parser.add_argument("--radar-position", nargs=3, type=float, default=(0.0, 0.0, 0.0))
    parser.add_argument("--max-range", type=float, default=12_000.0, help="3D range in metres")
    parser.add_argument(
        "--detection-probability", type=float, default=0.85, help="Baseline detection probability"
    )
    parser.add_argument(
        "--edge-detection-probability", type=float, help="Detection probability at maximum range"
    )
    parser.add_argument(
        "--azimuth-center-deg", type=float, default=0.0, help="Degrees clockwise from north"
    )
    parser.add_argument(
        "--azimuth-width-deg", type=float, default=360.0, help="Full width of the sector in degrees"
    )
    parser.add_argument("--save", type=Path, help="Save the plot instead of opening a window")
    args = parser.parse_args()

    try:
        config = RadarConfig(
            radar_position=tuple(args.radar_position),
            max_range=args.max_range,
            detection_probability=args.detection_probability,
            edge_detection_probability=args.edge_detection_probability,
            azimuth_center_deg=args.azimuth_center_deg,
            azimuth_width_deg=args.azimuth_width_deg,
        )
    except ValueError as error:
        parser.error(str(error))

    # Keep the demo timeline short enough to distinguish individual scans.
    scenario_config = ScenarioConfig(
        salvo_size=(5, 5), kind_weights={"mortar": 1.0, "rocket_short": 3.0, "rocket_long": 2.0}
    )
    scenario = generate_scenario(0, np.random.default_rng(args.seed), scenario_config)
    scans = list(scan_scenario(scenario, np.random.default_rng(args.radar_seed), config))
    times = np.array([scan.t for scan in scans])
    tracks: dict[int, list[Measurement]] = defaultdict(list)
    for scan in scans:
        for detection in scan.detections:
            tracks[detection.target_id].append(detection.measurement)

    fig, (coverage, errors) = plt.subplots(2, 1, sharex=True, figsize=(12, 7), layout="constrained")
    probability = f"{config.detection_probability:g}"
    if config.edge_detection_probability is not None:
        probability += f" to {config.edge_detection_probability:g} at range limit"
    print(
        f"Range: {args.max_range:g} m, detection probability: {probability}, "
        f"sector centre: {config.azimuth_center_deg % 360:g}°, width: {config.azimuth_width_deg:g}°"
    )
    print(f"Scans: {len(scans)}, empty: {sum(not scan.detections for scan in scans)}")
    print("Target    Out of range   Out of sector   Detected   Missed   First [s]*   Max gap [s]**")

    for row, record in enumerate(scenario.threats):
        trajectory = record.trajectory
        active = times[(times >= trajectory.t[0]) & (times < trajectory.t[-1])]
        visibility = np.array(
            [config.coverage(position)[0] for position in trajectory.sample(active)[:, :3]],
            dtype=str,
        )
        out_of_range = active[visibility == "out_of_range"]
        out_of_sector = active[visibility == "out_of_sector"]
        visible = active[visibility == "visible"]
        detections = tracks[record.target_id]
        detected_times = np.array([m.t for m in detections])
        missed = visible[~np.isin(visible, detected_times)]

        for ticks, color, marker, label in (
            (out_of_range, "0.7", ".", "Out of range"),
            (out_of_sector, "tab:purple", "|", "Out of sector"),
            (missed, "tab:orange", "x", "Missed"),
            (detected_times, "tab:blue", ".", "Detected"),
        ):
            coverage.plot(
                ticks,
                np.full(ticks.shape, row),
                marker=marker,
                linestyle="none",
                color=color,
                label=label if row == 0 else None,
            )

        delay = f"{detected_times[0] - trajectory.t[0]:.2f}" if detections else "—"
        gap = f"{np.diff(detected_times).max():.2f}" if len(detections) >= 2 else "—"
        print(
            f"#{record.target_id:<6} {len(out_of_range):>14} {len(out_of_sector):>15}"
            f" {len(detections):>10} {len(missed):>8} {delay:>12} {gap:>15}"
        )

        if detections:
            measured = np.stack([m.position for m in detections])
            true_positions = trajectory.sample(detected_times)[:, :3]
            error = np.linalg.norm(measured - true_positions, axis=1)
            errors.plot(detected_times, error, ".", label=f"#{record.target_id}")

    print("* From launch. ** Between consecutive detections.")
    coverage.set_title("Visibility and detections per scan")
    coverage.set_yticks(
        range(len(scenario.threats)), [f"#{r.target_id} {r.threat.kind}" for r in scenario.threats]
    )
    coverage.invert_yaxis()
    coverage.legend(ncol=4, loc="upper right")
    errors.set(xlabel="Scenario time [s]", ylabel="3D position error [m]")
    if errors.lines:
        errors.legend()
    else:
        errors.set_title("No measurements to compare")
    for ax in (coverage, errors):
        ax.grid(alpha=0.25)

    if args.save:
        fig.savefig(args.save, dpi=150)
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
