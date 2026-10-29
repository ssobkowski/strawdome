import math

import numpy as np

from strawdome.physics import GRAVITY, G, simulate
from strawdome.threats import Ballistic


def vacuum_projectile(speed: float, elevation_deg: float, **kw: float) -> Ballistic:
    params = {"mass": 10.0, "diameter": 0.1, "cd": 0.0} | kw
    return Ballistic(
        kind="test",
        launch_point=np.zeros(3),
        heading=math.radians(90),
        elevation=math.radians(elevation_deg),
        launch_speed=speed,
        **params,
    )


def test_no_drag_matches_analytic_range_and_time() -> None:
    v, el = 200.0, 30.0
    traj = vacuum_projectile(v, el).fly(dt=0.01)
    expected_range = v**2 * math.sin(2 * math.radians(el)) / G
    expected_tof = 2 * v * math.sin(math.radians(el)) / G
    assert traj.landed
    assert math.isclose(traj.impact_point[0], expected_range, rel_tol=1e-6)
    assert abs(traj.impact_point[1]) < 1e-6  # heading 90 deg = due east
    assert math.isclose(traj.impact_time, expected_tof, rel_tol=1e-6)


def test_drag_shortens_range() -> None:
    vacuum = vacuum_projectile(300.0, 45.0).fly().impact_point[0]
    draggy = vacuum_projectile(300.0, 45.0, cd=0.3).fly().impact_point[0]
    assert draggy < 0.9 * vacuum


def test_impact_is_interpolated_to_ground() -> None:
    traj = simulate(
        lambda _t, s: np.concatenate((s[3:], GRAVITY)),
        np.array([0.0, 0.0, 100.0, 10.0, 0.0, 0.0]),
        dt=0.3,
        t_max=60,
    )
    assert traj.impact_point[2] == 0.0
    assert math.isclose(traj.impact_time, math.sqrt(2 * 100 / G), rel_tol=1e-2)


def test_t_max_stops_flight() -> None:
    traj = simulate(lambda _t, s: np.zeros(6), np.array([0, 0, 1.0, 0, 0, 0]), dt=0.1, t_max=1)
    assert not traj.landed
