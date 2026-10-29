import math

import numpy as np
import pytest

from strawdome.threats import PRESETS, make_threat


@pytest.mark.parametrize("kind", PRESETS)
def test_threats_land_near_aim_point(kind: str) -> None:
    rng = np.random.default_rng(1)
    aim = np.array([500.0, -300.0, 0.0])
    for _ in range(3):
        traj = make_threat(kind, rng, aim_point=aim).fly()
        assert traj.landed
        miss = math.hypot(*(traj.impact_point - aim)[:2])
        assert miss < 1_500.0, f"{kind} missed by {miss:.0f} m"


def test_launch_time_offsets_trajectory() -> None:
    rng = np.random.default_rng(0)
    traj = make_threat("mortar", rng, aim_point=np.zeros(3), launch_time=12.5).fly()
    assert traj.t[0] == 12.5
