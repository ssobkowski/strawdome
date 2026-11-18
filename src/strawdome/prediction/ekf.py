from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np

from strawdome.physics import GRAVITY, SCALE_HEIGHT, Vec, air_density, rk4_step
from strawdome.radar import Measurement, RadarEstimate

H = np.hstack((np.eye(3), np.zeros((3, 4))))


@dataclass(frozen=True)
class EkfConfig:
    position_std: float = 20.0
    accel_noise: float = 5.0
    manoeuvre_accel_noise: float = 5_000.0
    gate: float = 16.0
    beta_noise: float = 1e-11
    beta0: float = 2e-4 # opór powietrza na początku
    beta_std: float = 1.5e-4
    dt: float = 0.05


@dataclass(frozen=True)
class EkfEstimate(RadarEstimate):
    beta: float
    covariance: Vec


def derivative(_t: float, s: Vec) -> Vec:
    v, beta = s[3:6], s[6]
    drag = -0.5 * air_density(float(s[2])) * beta * np.linalg.norm(v) * v
    return np.concatenate((v, GRAVITY + drag, [0.0]))


def jacobian(s: Vec) -> Vec:
    v, beta = s[3:6], s[6]
    speed = float(np.linalg.norm(v))
    k = 0.5 * air_density(float(s[2]))
    F = np.zeros((7, 7))
    F[0:3, 3:6] = np.eye(3)
    if speed > 0:
        F[3:6, 3:6] = -k * beta * (speed * np.eye(3) + np.outer(v, v) / speed)
    if s[2] > 0:
        F[3:6, 2] = k * beta * speed * v / SCALE_HEIGHT
    F[3:6, 6] = -k * speed * v
    return F


def propagate(x: Vec, P: Vec, t0: float, t1: float, q: float, config: EkfConfig) -> tuple[Vec, Vec]:
    steps = max(1, round((t1 - t0) / config.dt))
    h = (t1 - t0) / steps
    Q = np.diag([0.0] * 3 + [q] * 3 + [config.beta_noise]) * h
    for i in range(steps):
        Phi = np.eye(7) + jacobian(x) * h
        x = rk4_step(derivative, t0 + i * h, x, h)
        P = Phi @ P @ Phi.T + Q
    return x, P


def track_ekf(
    measurements: Iterable[Measurement], config: EkfConfig | None = None
) -> Iterator[EkfEstimate]:
    config = config or EkfConfig()
    R = np.eye(3) * config.position_std**2
    first = None
    x = P = None # [x, y, z, vx, vy, vz, beta]
    t = 0.0
    q = config.accel_noise

    for m in measurements:
        if first is None:
            first = m
            continue
        if x is None:
            dt = m.t - first.t
            x = np.concatenate((m.position, (m.position - first.position) / dt, [config.beta0]))
            velocity_var = 2 * config.position_std**2 / dt**2
            P = np.diag([config.position_std**2] * 3 + [velocity_var] * 3 + [config.beta_std**2])
        else:
            x, P = propagate(x, P, t, m.t, q, config)
            y = m.position - H @ x # innowacja
            S_inv = np.linalg.inv(H @ P @ H.T + R)
            q = config.manoeuvre_accel_noise if y @ S_inv @ y > config.gate else config.accel_noise
            K = P @ H.T @ S_inv
            x = x + K @ y
            A = np.eye(7) - K @ H
            P = A @ P @ A.T + K @ R @ K.T
            x[6] = max(x[6], 0.0)
        t = m.t
        yield EkfEstimate(t, x[:6].copy(), float(x[6]), P.copy())
