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
    beta = estimate.beta if isinstance(estimate, EkfEstimate) else config.beta

    def f(_t: float, s: Vec) -> Vec:
        vel = s[3:]
        drag = -0.5 * air_density(float(s[2])) * beta * float(np.linalg.norm(vel)) * vel
        return np.concatenate((vel, GRAVITY + drag))

    path = simulate(f, estimate.state, t0=estimate.t, dt=config.dt, t_max=config.t_max)
    zone = next((z.name for z in zones if z.contains(path.impact_point)), None)
    return Prediction(path, path.impact_point, path.impact_time, zone)
