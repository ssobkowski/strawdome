"""Threat models: anything that flies towards the defended area.

Two families:

* :class:`Ballistic` - force-based model (gravity + drag + optional rocket
  motor thrust). Unguided: once launched, physics alone decides where it lands.
  Covers mortars (no motor) and artillery rockets (short boost, then coast).
* :class:`Cruise` - kinematic "autopilot" model for slow, low, non-ballistic
  flyers (drones, cruise missiles). Instead of modelling thrust/lift/drag it
  steers its velocity towards a commanded velocity with limited acceleration,
  which is the standard way target motion is modelled in tracking literature.

All numbers in :data:`PRESETS` are rough, generic toy values chosen to give
plausible ranges and speeds, not data about any real weapon.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from strawdome.physics import (
    GRAVITY,
    G,
    Trajectory,
    Vec,
    bearing,
    direction,
    drag_acceleration,
    simulate,
)


@dataclass(kw_only=True)
class Threat(ABC):
    kind: str
    launch_point: Vec
    launch_time: float = 0.0  # absolute scenario time of launch [s]
    dt: float = 0.05  # integration step [s]
    t_max: float = 3_600.0  # safety cap on flight time [s]

    @abstractmethod
    def initial_state(self) -> Vec: ...

    @abstractmethod
    def acceleration(self, t: float, state: Vec) -> Vec:
        """Acceleration at ``t`` seconds *since launch*."""

    def fly(self, dt: float | None = None) -> Trajectory:
        def f(t: float, s: Vec) -> Vec:
            return np.concatenate((s[3:], self.acceleration(t - self.launch_time, s)))

        return simulate(
            f, self.initial_state(), t0=self.launch_time, dt=dt or self.dt, t_max=self.t_max
        )


@dataclass(kw_only=True)
class Ballistic(Threat):
    """Unguided projectile, optionally with a rocket motor that burns at launch."""

    heading: float  # compass heading [rad], 0 = north
    elevation: float  # launch angle above horizon [rad]
    launch_speed: float  # muzzle / rail-exit speed [m/s]
    mass: float  # mass without propellant [kg]
    diameter: float  # [m]
    cd: float  # drag coefficient
    propellant_mass: float = 0.0  # [kg], burnt linearly over burn_time
    thrust: float = 0.0  # [N], along the velocity vector
    burn_time: float = 0.0  # [s]

    @property
    def area(self) -> float:
        return math.pi * self.diameter**2 / 4

    def mass_at(self, t: float) -> float:
        if t < self.burn_time:
            return self.mass + self.propellant_mass * (1 - t / self.burn_time)
        return self.mass

    def initial_state(self) -> Vec:
        v0 = self.launch_speed * direction(self.heading, self.elevation)
        return np.concatenate((self.launch_point, v0))

    def acceleration(self, t: float, state: Vec) -> Vec:
        vel = state[3:]
        m = self.mass_at(t)
        a = GRAVITY + drag_acceleration(vel, state[2], mass=m, cd=self.cd, area=self.area)
        if t < self.burn_time:
            a = a + self.thrust / m * vel / np.linalg.norm(vel)
        return a


@dataclass(kw_only=True)
class Cruise(Threat):
    """Powered, steered flyer: climbs to cruise altitude, weaves towards the aim point, dives."""

    aim_point: Vec
    cruise_speed: float  # [m/s]
    cruise_altitude: float  # [m]
    dive_distance: float  # horizontal distance to aim point where the terminal dive starts [m]
    dive_speed: float  # [m/s]
    weave_amplitude: float = 0.0  # heading oscillation amplitude [rad]
    weave_period: float = 30.0  # [s]
    weave_phase: float = 0.0  # [rad]
    max_accel: float = 0.5 * G  # manoeuvre limit [m/s^2]
    response_time: float = 2.0  # how fast velocity converges to the command [s]
    dt: float = 0.1

    def initial_state(self) -> Vec:
        hdg = bearing(self.launch_point, self.aim_point)
        v0 = self.cruise_speed * direction(hdg, math.radians(15))
        return np.concatenate((self.launch_point, v0))

    def commanded_velocity(self, t: float, pos: Vec) -> Vec:
        to_aim = self.aim_point - pos
        if math.hypot(to_aim[0], to_aim[1]) < self.dive_distance:
            return self.dive_speed * to_aim / np.linalg.norm(to_aim)
        weave = self.weave_amplitude * math.sin(
            2 * math.pi * t / self.weave_period + self.weave_phase
        )
        hdg = bearing(pos, self.aim_point) + weave
        climb_limit = 0.3 * self.cruise_speed
        vz = float(np.clip((self.cruise_altitude - pos[2]) / 5.0, -climb_limit, climb_limit))
        return np.array([self.cruise_speed * math.sin(hdg), self.cruise_speed * math.cos(hdg), vz])

    def acceleration(self, t: float, state: Vec) -> Vec:
        a = (self.commanded_velocity(t, state[:3]) - state[3:]) / self.response_time
        norm = float(np.linalg.norm(a))
        if norm > self.max_accel:
            a = a * (self.max_accel / norm)
        return a


@dataclass(frozen=True)
class Preset:
    """Ranges to sample threat parameters from. ``(lo, hi)`` tuples are sampled uniformly."""

    family: type[Threat]
    launch_distance: tuple[float, float]  # horizontal distance launch -> aim [m]
    params: dict[str, tuple[float, float]]
    # Ballistic only: elevation interval searched to hit the aim point, and aiming error.
    elevation_deg: tuple[float, float] = (0.0, 0.0)
    heading_error_deg: float = 0.0
    elevation_error_deg: float = 0.0


PRESETS: dict[str, Preset] = {
    "mortar": Preset(
        family=Ballistic,
        launch_distance=(1_000.0, 4_000.0),
        params={
            "launch_speed": (250.0, 320.0),
            "mass": (12.0, 14.0),
            "diameter": (0.12, 0.12),
            "cd": (0.28, 0.35),
        },
        elevation_deg=(45.0, 85.0),  # high-angle fire
        heading_error_deg=0.5,
        elevation_error_deg=0.5,
    ),
    "rocket_short": Preset(
        family=Ballistic,
        launch_distance=(3_000.0, 9_000.0),
        params={
            "launch_speed": (20.0, 30.0),
            "mass": (18.0, 22.0),
            "propellant_mass": (8.0, 12.0),
            "thrust": (7_000.0, 8_000.0),
            "burn_time": (1.5, 1.8),
            "diameter": (0.115, 0.115),
            "cd": (0.35, 0.5),
        },
        elevation_deg=(10.0, 45.0),
        heading_error_deg=2.0,  # crude rockets are inaccurate
        elevation_error_deg=1.0,
    ),
    "rocket_long": Preset(
        family=Ballistic,
        launch_distance=(10_000.0, 24_000.0),
        params={
            "launch_speed": (30.0, 40.0),
            "mass": (40.0, 45.0),
            "propellant_mass": (20.0, 22.0),
            "thrust": (19_000.0, 22_000.0),
            "burn_time": (1.8, 2.0),
            "diameter": (0.122, 0.122),
            "cd": (0.3, 0.4),
        },
        elevation_deg=(10.0, 45.0),
        heading_error_deg=1.0,
        elevation_error_deg=0.5,
    ),
    "drone": Preset(
        family=Cruise,
        launch_distance=(20_000.0, 60_000.0),
        params={
            "cruise_speed": (40.0, 55.0),
            "cruise_altitude": (300.0, 1_500.0),
            "dive_distance": (800.0, 2_000.0),
            "dive_speed": (60.0, 80.0),
            "weave_amplitude": (0.0, math.radians(25)),
            "weave_period": (20.0, 60.0),
            "max_accel": (0.3 * G, 0.6 * G),
        },
    ),
    "cruise_missile": Preset(
        family=Cruise,
        launch_distance=(30_000.0, 65_000.0),
        params={
            "cruise_speed": (220.0, 260.0),
            "cruise_altitude": (60.0, 200.0),  # flies low
            "dive_distance": (1_000.0, 2_500.0),
            "dive_speed": (250.0, 280.0),
            "weave_amplitude": (0.0, math.radians(8)),
            "weave_period": (20.0, 40.0),
            "max_accel": (2 * G, 4 * G),
            "response_time": (1.0, 2.0),
        },
    ),
}


def horizontal_range(threat: Ballistic, dt: float = 0.1) -> float:
    traj = threat.fly(dt=dt)
    d = traj.impact_point - threat.launch_point
    return math.hypot(d[0], d[1])


def solve_elevation(threat: Ballistic, target_range: float, lo: float, hi: float) -> float:
    """Bisect launch elevation in [lo, hi] (radians) so ``threat`` lands at ``target_range``.

    Assumes range is monotonic on the interval. If the target is out of reach the
    closer end of the interval is returned, so the projectile falls short/long.
    """

    def err(el: float) -> float:
        threat.elevation = el
        return horizontal_range(threat) - target_range

    e_lo, e_hi = err(lo), err(hi)
    if e_lo * e_hi > 0:
        return lo if abs(e_lo) < abs(e_hi) else hi
    for _ in range(20):
        mid = (lo + hi) / 2
        e_mid = err(mid)
        if abs(e_mid) < 10.0:
            return mid
        if e_mid * e_lo > 0:
            lo, e_lo = mid, e_mid
        else:
            hi = mid
    return (lo + hi) / 2


def make_threat(
    kind: str,
    rng: np.random.Generator,
    *,
    aim_point: Vec,
    launch_time: float = 0.0,
    launch_bearing: float | None = None,
) -> Threat:
    """Sample a threat of ``kind`` launched from a random point and aimed at ``aim_point``.

    ``launch_bearing`` is the compass bearing *from the aim point to the launch site*;
    random if omitted. Ballistic threats get a realistic aiming error, so they do not
    land exactly on ``aim_point``.
    """
    preset = PRESETS[kind]
    params = {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in preset.params.items()}
    dist = float(rng.uniform(*preset.launch_distance))
    if launch_bearing is None:
        launch_bearing = float(rng.uniform(0, 2 * math.pi))
    launch_point = aim_point + dist * direction(launch_bearing, 0.0)
    launch_point[2] = 0.0

    if preset.family is Cruise:
        return Cruise(
            kind=kind,
            launch_point=launch_point,
            launch_time=launch_time,
            aim_point=aim_point,
            weave_phase=float(rng.uniform(0, 2 * math.pi)),
            **params,
        )

    threat = Ballistic(
        kind=kind,
        launch_point=launch_point,
        launch_time=launch_time,
        heading=bearing(launch_point, aim_point),
        elevation=0.0,
        **params,
    )
    lo, hi = (math.radians(e) for e in preset.elevation_deg)
    threat.elevation = solve_elevation(threat, dist, lo, hi)
    threat.elevation += math.radians(rng.normal(0, preset.elevation_error_deg))
    threat.heading += math.radians(rng.normal(0, preset.heading_error_deg))
    return threat
