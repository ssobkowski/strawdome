from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np

from strawdome.physics import GRAVITY, SCALE_HEIGHT, Vec, air_density, rk4_step
from strawdome.radar import Measurement, RadarEstimate
from strawdome.threats import PRESETS, Cruise

# stan: [x, y, z, vx, vy, vz, beta]
N = 7
H = np.hstack((np.eye(3), np.zeros((3, N - 3))))

type Motion = Literal["ballistic", "cruise"]


@dataclass(frozen=True)
class EkfConfig:
    motion: Motion = "ballistic"  # model ruchu: balistyczny albo stała prędkość (cruise)
    position_std: float = 20.0  # szum radaru
    accel_noise: float = 5.0  # nieufność do fizyki w normalnym locie
    cruise_accel_noise: float = 0.5
    manoeuvre_accel_noise: float = 5_000.0  # nieufność do fizyki, gdy pomiar nie pasuje
    gate: float = 16.0  # próg, gdy pomiar za bardzo odbiega od przewidywania
    beta_noise: float = 1e-11  # szum bety
    beta0: float = 1.8e-4  # opór powietrza na początku
    beta_std: float = 8.0e-5  # niepewność beta na początku
    wind: tuple[float, float, float] = (0.0, 0.0, 0.0)
    dt: float = 0.05  # krok czasu dla propagacji (0.5s / 0.05s = 10 kroków)


# (beta0, beta_std) priors per ballistic preset, calibrated from Cd * A / m and Mach drag tables.
_BALLISTIC_BETA_PRIORS: dict[str, tuple[float, float]] = {
    "mortar": (2.8e-4, 5.0e-5),
    "rocket_short": (2.0e-4, 1.2e-4),
    "rocket_long": (1.25e-4, 3.0e-5),
}


def motion_for_kind(kind: str) -> Motion:
    return "cruise" if issubclass(PRESETS[kind].family, Cruise) else "ballistic"


def ekf_config_for_kind(
    kind: str,
    *,
    position_std: float = 20.0,
    wind: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> EkfConfig:
    """Return an `EkfConfig` with motion model and drag prior tuned for `kind`."""
    motion = motion_for_kind(kind)
    prior = _BALLISTIC_BETA_PRIORS.get(kind) if motion == "ballistic" else None
    if prior is None:
        return EkfConfig(motion=motion, position_std=position_std, wind=wind)
    beta0, beta_std = prior
    return EkfConfig(
        motion=motion,
        position_std=position_std,
        beta0=beta0,
        beta_std=beta_std,
        wind=wind,
    )


@dataclass(frozen=True)
class EkfEstimate(RadarEstimate):
    beta: float  # opór
    wind: Vec  # [wx, wy, wz] wiatr użyty w modelu
    motion: Motion
    covariance: Vec  # macierz P, niepewność stanu


def derivative(s: Vec, wind: Vec) -> Vec:
    v, beta = s[3:6], s[6]
    u = v - wind  # prędkość względem powietrza
    drag = -0.5 * air_density(float(s[2])) * beta * np.linalg.norm(u) * u
    return np.concatenate((v, GRAVITY + drag, [0.0]))


def cruise_derivative(s: Vec, _wind: Vec) -> Vec:
    return np.concatenate((s[3:6], np.zeros(N - 3)))


def jacobian(s: Vec, wind: Vec) -> Vec:  # linearyzacja fizyki w danym punkcie
    v, beta = s[3:6], s[6]
    u = v - wind
    speed = float(np.linalg.norm(u))
    k = 0.5 * air_density(float(s[2]))
    F = np.zeros((N, N))
    F[0:3, 3:6] = np.eye(3)
    if speed > 0:
        D = -k * beta * (speed * np.eye(3) + np.outer(u, u) / speed)  # da/dv
        F[3:6, 3:6] = D
    F[3:6, 2] = k * beta * speed * u / SCALE_HEIGHT
    F[3:6, 6] = -k * speed * u
    return F


def cruise_jacobian(_s: Vec, _wind: Vec) -> Vec:
    F = np.zeros((N, N))
    F[0:3, 3:6] = np.eye(3)
    return F


def propagate(
    x: Vec, P: Vec, t0: float, t1: float, q: float, config: EkfConfig
) -> tuple[Vec, Vec]:
    f, jac = (
        (cruise_derivative, cruise_jacobian)
        if config.motion == "cruise"
        else (derivative, jacobian)
    )
    wind = np.array(config.wind)
    steps = max(1, round((t1 - t0) / config.dt))
    h = (t1 - t0) / steps
    Q = np.diag([0.0] * 3 + [q] * 3 + [config.beta_noise]) * h
    for i in range(steps):
        Phi = np.eye(N) + jac(x, wind) * h
        x = rk4_step(lambda _t, s: f(s, wind), t0 + i * h, x, h)
        P = Phi @ P @ Phi.T + Q
    return x, P


def track_ekf(
    measurements: Iterable[Measurement], config: EkfConfig | None = None
) -> Iterator[EkfEstimate]:
    config = config or EkfConfig()
    R = np.eye(3) * config.position_std**2  # niepewność pomiaru radaru
    q0 = config.cruise_accel_noise if config.motion == "cruise" else config.accel_noise
    first = None
    x = P = None  # [x, y, z, vx, vy, vz, beta]
    t = 0.0
    q = q0  # bieżąca nieufność do modelu

    for m in measurements:
        if first is None:
            first = m
            continue
        if x is None:
            dt = m.t - first.t
            velocity = (m.position - first.position) / dt
            x = np.concatenate((m.position, velocity, [config.beta0]))  # stan
            velocity_var = 2 * config.position_std**2 / dt**2
            P = np.diag(  # niepewność stanu
                [config.position_std**2] * 3 + [velocity_var] * 3 + [config.beta_std**2]
            )
        else:
            x, P = propagate(x, P, t, m.t, q, config)
            y = m.position - H @ x  # innowacja
            S_inv = np.linalg.inv(H @ P @ H.T + R)  # odwrotność błędu innowacji
            q = config.manoeuvre_accel_noise if y @ S_inv @ y > config.gate else q0
            K = P @ H.T @ S_inv  # wzmocnienie (1 - pewny radar, 0 - pewna fizyka)
            x = x + K @ y  # stan
            A = np.eye(N) - K @ H
            P = A @ P @ A.T + K @ R @ K.T  # niepewność
            x[6] = max(x[6], 0.0)
        t = m.t
        wind = np.array(config.wind)
        yield EkfEstimate(t, x[:6].copy(), float(x[6]), wind, config.motion, P.copy())
