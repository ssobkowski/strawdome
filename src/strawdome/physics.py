from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

type Vec = npt.NDArray[np.float64]

# (t, s) -> ds/dt, s = [x, y, z, vx, vy, vz]
type Derivative = Callable[[float, Vec], Vec]
# (t, s) -> a = [ax, ay, az]
type Acceleration = Callable[[float, Vec], Vec]


G = 9.80665  # [m/s^2]
GRAVITY: Vec = np.array([0.0, 0.0, -G])
RHO0 = 1.225  # gęstość powietrza przy ziemi [kg/m^3]
SCALE_HEIGHT = 8430.0  # [m], H = RT/(Mg)
SPEED_OF_SOUND = 340


def air_density(z: float) -> float:
    """
    rho(z) = rho0 * exp(-z / H)
    https://pl.wikipedia.org/wiki/Wzór_barometryczny
    """
    return RHO0 * math.exp(-z / SCALE_HEIGHT)


def drag_acceleration(v: Vec, rho: float, cd: float, area: float, mass: float) -> Vec:
    """
    F_op = 1/2 * rho * Cd * A * |v|^2 * (-v/|v|) = -1/2 * rho * Cd * A * |v|v
    a_op = F_op / m = -(rho * Cd * A)/(2 * m) * |v|v
    """
    k = (rho * cd * area) / (2 * mass)
    return -k * np.linalg.norm(v) * v


def thrust_acceleration(v: Vec, thrust: float, mass: float) -> Vec:
    """
    F_ciąg = T * v/|v|
    a_ciąg = T/m * v/|v|
    """
    return thrust / mass * v / np.linalg.norm(v)


def rk4_step(f: Derivative, t: float, s: Vec, dt: float) -> Vec:
    k1 = f(t, s)
    k2 = f(t + dt / 2, s + dt / 2 * k1)
    k3 = f(t + dt / 2, s + dt / 2 * k2)
    k4 = f(t + dt, s + dt * k3)
    return s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


@dataclass(frozen=True)
class Trajectory:
    t: Vec  # (N,)
    states: Vec  # (N, 6)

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
        return bool(abs(self.states[-1, 2]) < 1e-6)

    def sample(self, times: Vec) -> Vec:
        return np.column_stack([np.interp(times, self.t, self.states[:, i]) for i in range(6)])


@dataclass(frozen=True)
class Phase:
    """
    Fragment lotu
    """

    end: float  # koniec fazy [s]
    acceleration: Acceleration  # dostaje czas od początku lotu


def _state_derivative(acceleration: Acceleration) -> Derivative:
    """ds/dt = [v, a(t, s)]"""
    return lambda t, s: np.concatenate((s[3:], acceleration(t, s)))


def step_phase(phase: Phase, t: float, s: Vec, h: float) -> tuple[float, Vec, bool]:
    """
    Returns ``(new_t, new_s, hit_ground)``.
    """
    s_new = rk4_step(_state_derivative(phase.acceleration), t, s, h)
    if s_new[2] < 0.0:
        frac = float(s[2] / (s[2] - s_new[2]))
        s_hit = s + frac * (s_new - s)
        s_hit[2] = 0.0
        return t + frac * h, s_hit, True
    return t + h, s_new, False


def step_phases(phases: Sequence[Phase], t: float, s: Vec, dt: float) -> tuple[float, Vec, bool]:
    remaining = dt
    while remaining > 1e-9:
        phase = next((p for p in phases if t < p.end - 1e-9), None)
        if phase is None:
            return t, s, True
        h = min(remaining, phase.end - t)
        t, s, hit = step_phase(phase, t, s, h)
        if hit:
            return t, s, True
        remaining -= h
    return t, s, t >= phases[-1].end - 1e-9


def simulate_phases(phases: Sequence[Phase], s0: Vec, t0: float, dt: float) -> Trajectory:
    """
    RK4 faza po fazie, do ziemi albo do końca ostatniej fazy.
    """
    ts, ss = [0.0], [np.asarray(s0, dtype=float)]
    t, s = 0.0, ss[0]
    for phase in phases:
        while phase.end - t > 1e-9:
            last = phase.end - t <= dt
            h = phase.end - t if last else dt
            t_new, s_new, hit = step_phase(phase, t, s, h)
            t = phase.end if (last and not hit) else t_new
            s = s_new
            ts.append(t)
            ss.append(s)
            if hit:
                return Trajectory(t0 + np.array(ts), np.array(ss))
    return Trajectory(t0 + np.array(ts), np.array(ss))


def simulate(f: Derivative, s0: Vec, *, t0: float = 0.0, dt: float, t_max: float) -> Trajectory:
    """Lot jednofazowy."""
    return simulate_phases([Phase(t_max, lambda t, s: f(t0 + t, s)[3:])], s0, t0=t0, dt=dt)
