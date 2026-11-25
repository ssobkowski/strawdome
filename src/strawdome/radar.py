"""Single-object position measurements and Kalman filtering with Stone Soup."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
from stonesoup.models.measurement.linear import LinearGaussian
from stonesoup.models.transition.linear import (
    CombinedLinearGaussianTransitionModel,
    ConstantVelocity,
)
from stonesoup.predictor.kalman import KalmanPredictor
from stonesoup.types.detection import Detection
from stonesoup.types.hypothesis import SingleHypothesis
from stonesoup.types.state import GaussianState
from stonesoup.updater.kalman import KalmanUpdater

from strawdome.physics import Trajectory, Vec


@dataclass(frozen=True)
class RadarConfig:
    scan_period: float = 0.5  # [s]
    position_std: float = 20.0  # measurement noise [m]
    process_noise: float = 100.0  # velocity diffusion [m^2/s^3]
    initial_velocity_std: float = 500.0  # [m/s]

    def __post_init__(self) -> None:
        for name in ("scan_period", "position_std", "initial_velocity_std"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.process_noise) or self.process_noise < 0:
            raise ValueError("process_noise must be finite and non-negative")


@dataclass(frozen=True)
class RadarEstimate:
    t: float
    state: Vec  # [x, y, z, vx, vy, vz], metres and seconds


@dataclass(frozen=True)
class Measurement:
    t: float
    position: Vec  # [x, y, z], metres


def measure_trajectory(
    trajectory: Trajectory, rng: np.random.Generator, config: RadarConfig | None = None
) -> Iterator[Measurement]:
    config = config or RadarConfig()
    for t in np.arange(trajectory.t[0], trajectory.t[-1], config.scan_period):
        position = trajectory.sample(np.array([t]))[0, :3]
        yield Measurement(float(t), position + rng.normal(0.0, config.position_std, size=3))


def track_trajectory(
    trajectory: Trajectory, rng: np.random.Generator, config: RadarConfig | None = None
) -> Iterator[RadarEstimate]:
    """Yield causal estimates from launch until before the trajectory ends.

    Only sampled positions are observed. Initial velocity is zero with high uncertainty.
    """
    config = config or RadarConfig()
    measurement_model = LinearGaussian(
        ndim_state=6,
        mapping=(0, 2, 4),
        noise_covar=np.eye(3) * config.position_std**2,
    )
    transition_model = CombinedLinearGaussianTransitionModel(
        [ConstantVelocity(config.process_noise) for _ in range(3)]
    )
    predictor = KalmanPredictor(transition_model)
    updater = KalmanUpdater(measurement_model)
    epoch = datetime(2000, 1, 1, tzinfo=UTC)
    prior = None

    for measurement in measure_trajectory(trajectory, rng, config):
        t, measured_position = measurement.t, measurement.position
        timestamp = epoch + timedelta(seconds=t)
        detection = Detection(
            measured_position, timestamp=timestamp, measurement_model=measurement_model
        )
        if prior is None:
            # Stone Soup uses [x, vx, y, vy, z, vz] internally.
            state = np.zeros(6)
            state[::2] = measured_position
            covariance = np.diag([config.position_std**2, config.initial_velocity_std**2] * 3)
            prior = GaussianState(state, covariance, timestamp=timestamp)
        else:
            prediction = predictor.predict(prior, timestamp=timestamp)
            prior = updater.update(SingleHypothesis(prediction, detection))

        state = np.asarray(prior.state_vector).ravel()[[0, 2, 4, 1, 3, 5]]
        yield RadarEstimate(t, state)
