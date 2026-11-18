"""Run with ``uv run python examples/radar.py``."""

import numpy as np

from strawdome.radar import track_trajectory
from strawdome.threats import make_threat


def main() -> None:
    threat = make_threat("mortar", np.random.default_rng(3), aim_point=np.zeros(3))
    trajectory = threat.fly()

    print("t x y z vx vy vz")
    for estimate in track_trajectory(trajectory, np.random.default_rng(4)):
        print(f"{estimate.t:.2f}", *(f"{value:.2f}" for value in estimate.state))


if __name__ == "__main__":
    main()
