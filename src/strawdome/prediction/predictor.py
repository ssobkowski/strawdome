from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, replace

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
    dive_distance: float = 1_500.0
    cruise_window: float = 90.0
    fast_cruise_window: float = 45.0
    fast_cruise_speed: float = 150.0
    dive_confirm: float = 2.0
    dive_imminent: float = 3.0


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
    history: Sequence[RadarEstimate] | None = None,
) -> Prediction:
    config = config or PredictorConfig()
    if isinstance(estimate, EkfEstimate) and estimate.motion == "cruise":
        if history and not dive_confirmed(history, config):
            fast = np.hypot(*estimate.state[3:5]) > config.fast_cruise_speed
            window = config.fast_cruise_window if fast else config.cruise_window
            estimate = smooth_cruise(estimate, history, window)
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


def is_diving(estimate: RadarEstimate, config: PredictorConfig) -> bool:
    p, v = estimate.state[:3], estimate.state[3:]
    if v[2] >= 0:
        return False
    ground = p + v * (-p[2] / v[2])
    return float(np.hypot(*(ground[:2] - p[:2]))) <= config.max_dive_distance


def dive_confirmed(history: Sequence[RadarEstimate], config: PredictorConfig) -> bool:
    last = history[-1]
    now = last.t
    if is_diving(last, config) and -last.state[2] / last.state[5] <= config.dive_imminent:
        return True
    if now - history[0].t < config.dive_confirm:
        return False
    start = bisect_left(history, now - config.dive_confirm, key=lambda e: e.t)
    return all(is_diving(e, config) for e in history[start:])


def smooth_cruise(
    estimate: EkfEstimate, history: Sequence[RadarEstimate], window: float
) -> EkfEstimate:
    velocity = estimate.state[3:].copy()
    old = history[bisect_left(history, estimate.t - window, key=lambda e: e.t)]
    if estimate.t - history[0].t >= window and estimate.t > old.t:
        velocity = (estimate.state[:3] - old.state[:3]) / (estimate.t - old.t)
    velocity[2] = 0.0
    return replace(estimate, state=np.concatenate((estimate.state[:3], velocity)))


def predict_cruise(
    estimate: RadarEstimate, zones: tuple[ProtectedZone, ...], config: PredictorConfig
) -> Prediction:
    p, v = estimate.state[:3], estimate.state[3:]
    horizon = config.cruise_horizon
    t_hit, impact = horizon, p + v * horizon
    diving = False
    if v[2] < 0:
        t_ground = -p[2] / v[2]
        ground = p + v * t_ground
        if t_ground < horizon and np.hypot(*(ground[:2] - p[:2])) <= config.max_dive_distance:
            t_hit, impact, diving = t_ground, ground, True

    v_h2 = float(v[0] ** 2 + v[1] ** 2)
    zone_hit = False
    best = None
    miss = None
    for z in zones:
        if v_h2 == 0:
            break
        c = np.array(z.center)
        offset = c - p[:2]
        t_c = float(np.clip(offset @ v[:2] / v_h2, 0.0, horizon))
        closest = p + v * t_c
        gap = float(np.hypot(*(closest[:2] - c))) - z.radius
        if gap <= 0 and t_c < t_hit:
            angle = abs(np.arctan2(v[0] * offset[1] - v[1] * offset[0], v[:2] @ offset))
            if best is None or angle < best[0]:
                best = (angle, t_c, closest)
        elif gap > 0 and (miss is None or gap < miss[0]):
            miss = (gap, t_c, closest)

    if best is not None:
        t_hit, impact, zone_hit = best[1], best[2], True
    if not zone_hit and miss is not None and miss[1] < t_hit:
        t_hit, impact = miss[1], miss[2]

    impact = np.array([impact[0], impact[1], 0.0])
    ts = np.linspace(0.0, t_hit, max(2, int(t_hit / config.dt) + 1))
    speed_h = float(np.sqrt(v_h2))
    if diving or speed_h == 0:
        pos = p + np.outer(ts, v)
        pos[-1] = impact
    else:
        v_level = np.array([v[0], v[1], 0.0])
        t_dive = max(0.0, t_hit - config.dive_distance / speed_h)
        dive_start = p + v_level * t_dive
        frac = np.clip((ts - t_dive) / max(t_hit - t_dive, 1e-9), 0.0, 1.0)[:, None]
        pos = np.where(
            ts[:, None] <= t_dive,
            p + np.outer(ts, v_level),
            dive_start + frac * (impact - dive_start),
        )
    vel = np.gradient(pos, ts, axis=0) if t_hit > 0 else np.tile(v, (len(ts), 1))
    path = Trajectory(estimate.t + ts, np.hstack((pos, vel)))
    zone = next((z.name for z in zones if z.contains(impact)), None)
    return Prediction(path, impact, estimate.t + t_hit, zone)
