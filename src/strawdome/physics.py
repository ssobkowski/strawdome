"""Core physics: atmosphere, forces and numerical integration.

Conventions (used everywhere in the project):

* SI units: metres, seconds, kilograms, newtons. Angles are radians in code
  unless a name ends in ``_deg``.
* Local flat-earth ENU frame: x = east, y = north, z = up. The origin is the
  centre of the defended area and z = 0 is the ground.
* A *state* is a 6-vector ``[x, y, z, vx, vy, vz]``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

type Vec = npt.NDArray[np.float64]

G = 9.80665  # standard gravity [m/s^2]
GRAVITY = np.array([0.0, 0.0, -G])
RHO0 = 1.225  # sea-level air density [kg/m^3]
SCALE_HEIGHT = 8_500.0  # exponential-atmosphere scale height [m]

# (t, state) -> d(state)/dt
type Derivative = Callable[[float, Vec], Vec]


def air_density(z: float) -> float:
    """Exponential atmosphere: rho(z) = rho0 * exp(-z / H)."""
    return RHO0 * math.exp(-max(z, 0.0) / SCALE_HEIGHT)


def drag_acceleration(vel: Vec, z: float, *, mass: float, cd: float, area: float) -> Vec:
    """Quadratic drag, F = -1/2 rho Cd A |v| v, divided by mass."""
    speed = float(np.linalg.norm(vel))
    if speed == 0.0:
        return np.zeros(3)
    return -0.5 * air_density(z) * cd * area * speed * vel / mass


def direction(heading: float, elevation: float) -> Vec:
    """Unit vector for a compass heading (0 = north, clockwise) and elevation above horizon."""
    ce = math.cos(elevation)
    return np.array([ce * math.sin(heading), ce * math.cos(heading), math.sin(elevation)])


def bearing(src: Vec, dst: Vec) -> float:
    """Compass bearing from ``src`` to ``dst`` (0 = north, pi/2 = east)."""
    return math.atan2(dst[0] - src[0], dst[1] - src[1])


def rk4_step(f: Derivative, t: float, s: Vec, dt: float) -> Vec:
    """One classical 4th-order Runge-Kutta step."""
    k1 = f(t, s)
    k2 = f(t + dt / 2, s + dt / 2 * k1)
    k3 = f(t + dt / 2, s + dt / 2 * k2)
    k4 = f(t + dt, s + dt * k3)
    return s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


@dataclass(frozen=True)
class Trajectory:
    """Ground-truth flight path: times ``t`` (N,) and states (N, 6)."""

    t: Vec
    states: Vec

    @property
    def pos(self) -> Vec:
        return self.states[:, :3]

    @property
    def vel(self) -> Vec:
        return self.states[:, 3:]

    @property
    def impact_point(self) -> Vec:
        return self.states[-1, :3]

    @property
    def impact_time(self) -> float:
        return float(self.t[-1])

    @property
    def landed(self) -> bool:
        """False if the simulation stopped on ``t_max`` before reaching the ground."""
        return bool(abs(self.states[-1, 2]) < 1e-6)

    def sample(self, times: Vec) -> Vec:
        """Linearly interpolated states at ``times`` (must lie within ``t``)."""
        return np.column_stack([np.interp(times, self.t, self.states[:, i]) for i in range(6)])


def simulate(f: Derivative, s0: Vec, *, t0: float = 0.0, dt: float, t_max: float) -> Trajectory:
    """Integrate ``f`` from ``s0`` until the body hits the ground (z < 0) or ``t_max`` elapses.

    The final sample is linearly interpolated to lie exactly on z = 0.
    """
    ts = [t0]
    ss = [np.asarray(s0, dtype=float)]
    t, s = t0, ss[0]
    while t - t0 < t_max:
        s_new = rk4_step(f, t, s, dt)
        if s_new[2] < 0.0:
            frac = s[2] / (s[2] - s_new[2])
            s_hit = s + frac * (s_new - s)
            s_hit[2] = 0.0
            ts.append(t + frac * dt)
            ss.append(s_hit)
            break
        t, s = t + dt, s_new
        ts.append(t)
        ss.append(s)
    return Trajectory(t=np.array(ts), states=np.array(ss))
