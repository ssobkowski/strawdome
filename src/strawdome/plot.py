"""3D visualisation of a scenario (matplotlib)."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from strawdome.scenario import Scenario


def plot_scenario(sc: Scenario, save: Path | None = None) -> None:
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(projection="3d")
    km = 1e-3

    theta = np.linspace(0, 2 * math.pi, 100)
    for z in sc.config.zones:
        ax.plot(
            (z.center[0] + z.radius * np.sin(theta)) * km,
            (z.center[1] + z.radius * np.cos(theta)) * km,
            0,
            color="tab:green",
        )
        ax.text(z.center[0] * km, z.center[1] * km, 0, z.name, color="tab:green")

    for r in sc.threats:
        pos = r.trajectory.pos * km
        color = "tab:red" if r.is_threat else "tab:blue"
        ax.plot(*pos.T, color=color, label=f"#{r.target_id} {r.threat.kind}")
        ax.scatter(*pos[-1], marker="x", s=60, color=color)

    ax.set_xlabel("east [km]")
    ax.set_ylabel("north [km]")
    ax.set_zlabel("up [km]")
    ax.set_title(f"scenario {sc.scenario_id}: red = lands in a protected zone")
    ax.legend(loc="upper left", fontsize="small")
    if save:
        fig.savefig(save, dpi=120, bbox_inches="tight")
    else:
        plt.show()
