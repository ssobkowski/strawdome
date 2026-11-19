import itertools
import math

import numpy as np
import pytest

from strawdome.physics import (
    GRAVITY,
    G,
    air_density,
    drag_acceleration,
    simulate,
    thrust_acceleration,
)
from strawdome.threats import Mortar, Rocket


def mortar(speed: float, elevation_deg: float, **kw: float) -> Mortar:
    params = {"mass": 10.0, "diameter": 0.1, "cd": 0.0} | kw
    return Mortar(
        kind="test",
        launch_point=np.zeros(3),
        heading=math.radians(90),  # na wschód, czyli wzdłuż x
        elevation=math.radians(elevation_deg),
        launch_speed=speed,
        **params,
    )


def rocket(elevation_deg: float = 30.0, **kw: float) -> Rocket:
    params = {
        "launch_point": np.zeros(3),
        "mass": 20.0,
        "propellant_mass": 10.0,
        "thrust": 7500.0,
        "burn_time": 1.62,
        "diameter": 0.115,
        "cd": 0.4,
        "launch_speed": 25.0,
    } | kw
    return Rocket(
        kind="test",
        heading=math.radians(90),
        elevation=math.radians(elevation_deg),
        **params,
    )


# --- siły ---


def test_no_drag_on_static_object():
    assert np.allclose(drag_acceleration(np.zeros(3), air_density(0), 0.3, 0.01, 12), 0)


@pytest.mark.parametrize(
    "v",
    [
        np.array([0.1, 0.2, 0.3]),
        np.array([-5.0, 12.0, -3.5]),
        np.array([100.0, 0.0, 0.0]),
        np.array([0.0, -0.001, 0.0]),
    ],
)
def test_drag_opposes_velocity(v):
    assert np.dot(drag_acceleration(v, air_density(0), 0.3, 0.01, 13), v) < 0


@pytest.mark.parametrize("v", [np.array([0.1, 0.2, 0.3]), np.array([-5.0, 12.0, -3.5])])
def test_thrust_along_velocity(v):
    assert np.dot(thrust_acceleration(v, 7500, 30), v) > 0


@pytest.mark.parametrize("speed", [1.0, 25.0, 500.0])
def test_thrust_does_not_depend_on_speed(speed):
    v = speed * np.array([0.6, 0.0, 0.8])  # (0.6, 0, 0.8) ma długość 1
    assert math.isclose(np.linalg.norm(thrust_acceleration(v, 7500, 30)), 7500 / 30)


# --- atmosfera ---


def test_air_density_at_ground_and_scale_height():
    assert air_density(0) == pytest.approx(1.225)
    assert air_density(8430) == pytest.approx(1.225 / math.e)


def test_air_density_decreases_with_height():
    rhos = [air_density(z) for z in range(0, 2000, 100)]
    assert all(a > b for a, b in itertools.pairwise(rhos))


# --- masa ---


def test_rocket_mass_burns_linearly_then_stays():
    r = rocket(burn_time=1.6)
    assert [r.mass_at(t) for t in (0.0, 0.8, 1.6, 5.0)] == pytest.approx([30, 25, 20, 20])


def test_mortar_mass_is_constant():
    m = mortar(300.0, 45.0, mass=13.0)
    assert m.mass_at(0.0) == m.mass_at(30.0) == 13.0


def test_phase_count():
    assert len(mortar(300.0, 45.0).phases()) == 1
    assert len(rocket().phases()) == 2


# --- całkowanie ---


def test_no_drag_matches_analytic_range_and_time():
    v, el = 200.0, 30.0
    traj = mortar(v, el).fly(dt=0.01)
    expected_range = v**2 * math.sin(2 * math.radians(el)) / G
    expected_tof = 2 * v * math.sin(math.radians(el)) / G
    assert traj.landed
    assert math.isclose(traj.impact_point[0], expected_range, rel_tol=1e-6)
    assert abs(traj.impact_point[1]) < 1e-6
    assert math.isclose(traj.impact_time, expected_tof, rel_tol=1e-6)


def test_drag_shortens_range():
    vacuum = mortar(300.0, 45.0).fly().impact_point[0]
    draggy = mortar(300.0, 45.0, cd=0.3).fly().impact_point[0]
    assert draggy < 0.9 * vacuum


def test_impact_is_interpolated_to_ground():
    traj = simulate(
        lambda _t, s: np.concatenate((s[3:], GRAVITY)),
        np.array([0.0, 0.0, 100.0, 10.0, 0.0, 0.0]),
        dt=0.3,
        t_max=60,
    )
    assert traj.impact_point[2] == 0.0
    assert math.isclose(traj.impact_time, math.sqrt(2 * 100 / G), rel_tol=1e-2)


def test_t_max_stops_flight():
    traj = simulate(lambda _t, s: np.zeros(6), np.array([0, 0, 1.0, 0, 0, 0]), dt=0.1, t_max=1)
    assert not traj.landed
    assert traj.t[-1] == pytest.approx(1.0)


def test_burnout_lands_exactly_on_a_step():
    r = rocket(launch_time=3.0)
    assert np.isclose(r.fly().t, 3.0 + r.burn_time).any()


def test_rocket_hitting_ground_during_boost_stops_there():
    r = rocket(elevation_deg=-10.0, launch_point=np.array([0.0, 0.0, 10.0]))
    traj = r.fly()
    assert traj.landed
    assert traj.impact_time < r.burn_time


@pytest.mark.parametrize("dt", [0.1, 0.04, 0.03])
def test_rocket_converges_like_rk4(dt):
    """Połowa kroku ma dać ok. 16x mniejszy błąd (RK4 = 4. rząd).

    Gdy wyłączenie silnika wypada w środku kroku, błąd skacze zależnie od tego, gdzie
    wypada burn_time względem spojrzeń RK4: stosunek wychodzi 0.3, 4 i 2 dla tych dt
    (a dla dt = 0.05 przypadkiem 14, dlatego jedna para kroków nie wystarcza).
    Porównujemy stan w t = 10 s (t_max), przed upadkiem, żeby nie mierzyć interpolacji.
    """
    r = rocket(t_max=10.0, cd=0.0)
    ref = r.fly(dt=0.002).impact_point
    err_dt, err_half = (np.linalg.norm(r.fly(dt=h).impact_point - ref) for h in (dt, dt / 2))
    assert err_dt / err_half > 8
    assert err_dt < 1.0  # [m]; bez podziału na fazy jest tu 7-29 m
