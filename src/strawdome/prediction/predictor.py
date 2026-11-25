from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from strawdome.physics import GRAVITY, Trajectory, Vec, air_density, simulate
from strawdome.prediction.ekf import EkfEstimate
from strawdome.radar import RadarEstimate
from strawdome.scenario import ProtectedZone


@dataclass(frozen=True)
class PredictorConfig:
    beta: float = 3e-4
    dt: float = 0.1
    t_max: float = 600.0
    cruise_horizon: float = 1_800.0
    max_dive_distance: float = 3_000.0


@dataclass(frozen=True)
class Prediction:
    path: Trajectory
    impact_point: Vec
    impact_time: float
    zone: str | None

    @property
    def is_threat(self) -> bool:
        return self.zone is not None

    def position_at(self, t: float) -> Vec:
        return self.path.sample(np.array([t]))[0, :3]


def predict(
    estimate: RadarEstimate,
    zones: tuple[ProtectedZone, ...],
    config: PredictorConfig | None = None,
) -> Prediction:
    config = config or PredictorConfig()
    if isinstance(estimate, EkfEstimate) and estimate.motion == "cruise":
        return predict_cruise(estimate, zones, config)
    beta = estimate.beta if isinstance(estimate, EkfEstimate) else config.beta
    wind = estimate.wind if isinstance(estimate, EkfEstimate) else np.zeros(3)

    def f(_t: float, s: Vec) -> Vec:
        vel = s[3:]
        u = vel - wind  # prędkość względem powietrza
        drag = -0.5 * air_density(float(s[2])) * beta * float(np.linalg.norm(u)) * u
        return np.concatenate((vel, GRAVITY + drag))

    path = simulate(f, estimate.state, t0=estimate.t, dt=config.dt, t_max=config.t_max)
    zone = next((z.name for z in zones if z.contains(path.impact_point)), None)
    return Prediction(path, path.impact_point, path.impact_time, zone)


def predict_cruise(
    estimate: RadarEstimate, zones: tuple[ProtectedZone, ...], config: PredictorConfig
) -> Prediction:
    p, v = estimate.state[:3], estimate.state[3:]
    horizon = config.cruise_horizon
    t_hit, impact = horizon, p + v * horizon
    if v[2] < 0:
        t_ground = -p[2] / v[2]
        ground = p + v * t_ground
        if t_ground < horizon and np.hypot(*(ground[:2] - p[:2])) <= config.max_dive_distance:
            t_hit, impact = t_ground, ground

    v_h2 = float(v[0] ** 2 + v[1] ** 2)
    zone_hit = False
    miss = None
    for z in zones:
        if v_h2 == 0:
            break
        c = np.array(z.center)
        t_c = float(np.clip((c - p[:2]) @ v[:2] / v_h2, 0.0, horizon))
        closest = p + v * t_c
        gap = float(np.hypot(*(closest[:2] - c))) - z.radius
        if gap <= 0 and t_c < t_hit:
            t_hit, impact, zone_hit = t_c, closest, True
        elif gap > 0 and (miss is None or gap < miss[0]):
            miss = (gap, t_c, closest)


    if not zone_hit and miss is not None and miss[1] < t_hit:
        t_hit, impact = miss[1], miss[2]

    impact = np.array([impact[0], impact[1], 0.0])
    ts = np.linspace(0.0, t_hit, max(2, int(t_hit / config.dt) + 1))
    pos = p + np.outer(ts, v)
    pos[-1] = impact
    path = Trajectory(estimate.t + ts, np.hstack((pos, np.tile(v, (len(ts), 1)))))
    zone = next((z.name for z in zones if z.contains(impact)), None)
    return Prediction(path, impact, estimate.t + t_hit, zone)
