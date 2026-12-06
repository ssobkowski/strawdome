"""Simulated radar scans, position measurements, and an optional linear tracker."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Literal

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

if TYPE_CHECKING:
    from strawdome.scenario import Scenario
    from strawdome.world import WorldSnapshot


type RadarVisibility = Literal["visible", "out_of_range", "out_of_sector"]


@dataclass(frozen=True)
class RadarConfig:
    scan_period: float = 0.5  # [s]
    position_std: float = 20.0  # measurement noise [m]
    process_noise: float = 100.0  # velocity diffusion [m^2/s^3]
    initial_velocity_std: float = 500.0  # [m/s]
    radar_position: tuple[float, float, float] = (0.0, 0.0, 0.0)  # ENU [m]
    max_range: float | None = None  # slant range [m]; None means unlimited
    detection_probability: float = 1.0  # baseline per target per scan
    edge_detection_probability: float | None = None  # at max_range; None keeps a constant rate
    azimuth_center_deg: float = 0.0  # clockwise from north [deg]
    azimuth_width_deg: float = 360.0  # total horizontal width [deg]

    def __post_init__(self) -> None:
        for name in ("scan_period", "position_std", "initial_velocity_std"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.process_noise) or self.process_noise < 0:
            raise ValueError("process_noise must be finite and non-negative")
        if len(self.radar_position) != 3 or not all(map(math.isfinite, self.radar_position)):
            raise ValueError("radar_position must contain three finite coordinates")
        if self.max_range is not None and (
            not math.isfinite(self.max_range) or self.max_range <= 0
        ):
            raise ValueError("max_range must be finite and positive or None")
        if not 0 <= self.detection_probability <= 1:
            raise ValueError("detection_probability must be between 0 and 1")
        if self.edge_detection_probability is not None:
            if self.max_range is None:
                raise ValueError("edge_detection_probability requires a finite max_range")
            if not 0 <= self.edge_detection_probability <= self.detection_probability:
                raise ValueError(
                    "edge_detection_probability must be between 0 and detection_probability"
                )
        if not math.isfinite(self.azimuth_center_deg):
            raise ValueError("azimuth_center_deg must be finite")
        if not 0 < self.azimuth_width_deg <= 360:
            raise ValueError("azimuth_width_deg must be greater than 0 and at most 360")

    def in_range(self, position: Vec) -> bool:
        """Check whether a true ENU position is within configured 3D range."""
        return self.max_range is None or math.dist(self.radar_position, position) <= self.max_range

    def coverage(self, position: Vec) -> tuple[RadarVisibility, float]:
        """Return geometric visibility and detection probability for a true ENU position."""
        if not self.in_range(position):
            return "out_of_range", 0.0

        if self.azimuth_width_deg < 360:
            east = position[0] - self.radar_position[0]
            north = position[1] - self.radar_position[1]
            if east != 0 or north != 0:
                azimuth = math.degrees(math.atan2(east, north))
                offset = math.remainder(azimuth - self.azimuth_center_deg % 360, 360)
                # Keep the sector boundary inclusive despite angle rounding.
                if abs(offset) > self.azimuth_width_deg / 2 + 1e-12:
                    return "out_of_sector", 0.0

        near = self.detection_probability
        edge = self.edge_detection_probability
        if edge is None or self.max_range is None:
            return "visible", near

        fraction = math.dist(self.radar_position, position) / self.max_range
        return "visible", (1 - fraction) * near + fraction * edge


@dataclass(frozen=True)
class RadarEstimate:
    t: float
    state: Vec  # [x, y, z, vx, vy, vz], metres and seconds


@dataclass(frozen=True)
class Measurement:
    t: float
    position: Vec  # [x, y, z], metres


@dataclass(frozen=True)
class RadarDetection:
    """A measurement labelled by the simulator's target ID within one scenario."""

    target_id: int
    measurement: Measurement


@dataclass(frozen=True)
class RadarScan:
    """All detections made at one time on the shared scenario clock."""

    t: float
    detections: tuple[RadarDetection, ...]


def _noisy_measurement(
    t: float, position: Vec, rng: np.random.Generator, position_std: float
) -> Measurement:
    return Measurement(t, position + rng.normal(0.0, position_std, size=3))


def _scan_positions(
    t: float,
    positions: Iterable[tuple[int, Vec]],
    rng: np.random.Generator,
    config: RadarConfig,
) -> RadarScan:
    detections = []
    for target_id, position in positions:
        visibility, probability = config.coverage(position)
        if visibility != "visible":
            continue
        if probability < 1 and rng.random() >= probability:
            continue
        measurement = _noisy_measurement(t, position, rng, config.position_std)
        detections.append(RadarDetection(target_id, measurement))
    return RadarScan(t, tuple(detections))


def scan_snapshot(
    snapshot: WorldSnapshot, config: RadarConfig | None, rng: np.random.Generator
) -> RadarScan:
    """Scan the active positions from a single live snapshot at its simulation time."""
    return _scan_positions(
        snapshot.t, snapshot.active_threat_positions.items(), rng, config or RadarConfig()
    )


@dataclass
class LiveRadar:
    """Schedule scans on the simulation clock, one instance per live session."""

    config: RadarConfig
    rng: np.random.Generator
    _next_tick: int = field(default=0, init=False, repr=False)

    def update(self, snapshot: WorldSnapshot) -> RadarScan | None:
        """Scan on the first snapshot due for a scan period; otherwise return None.

        Pass snapshots in time order. When a step crosses several scan ticks, the
        current snapshot supplies just one scan, timed at the actual sample time.
        A scan with no detections is returned as an empty RadarScan.
        """
        period = self.config.scan_period
        tolerance = min(1e-9, period * 1e-6)  # rounding from successive world steps
        due_tick = math.floor((snapshot.t + tolerance) / period)
        if due_tick < self._next_tick:
            return None

        scan = scan_snapshot(snapshot, self.config, self.rng)
        self._next_tick = due_tick + 1
        return scan


def measure_trajectory(
    trajectory: Trajectory, rng: np.random.Generator, config: RadarConfig | None = None
) -> Iterator[Measurement]:
    """Sample one trajectory at launch-relative intervals without scan visibility rules."""
    config = config or RadarConfig()
    for t in np.arange(trajectory.t[0], trajectory.t[-1], config.scan_period):
        position = trajectory.sample(np.array([t]))[0, :3]
        yield _noisy_measurement(float(t), position, rng, config.position_std)


def scan_scenario(
    scenario: Scenario, rng: np.random.Generator, config: RadarConfig | None = None
) -> Iterator[RadarScan]:
    """Scan all targets at multiples of scan_period relative to scenario time zero.

    Yield every scan from the earliest launch until before the last flight ends,
    including scans without detections. Check each target's flight interval,
    range and sector before drawing a detection and applying measurement noise.
    """
    if not scenario.threats:
        return

    config = config or RadarConfig()
    start = min(record.trajectory.t[0] for record in scenario.threats)
    end = max(record.trajectory.t[-1] for record in scenario.threats)
    period = config.scan_period
    for tick in range(math.floor(start / period), math.ceil(end / period) + 1):
        t = tick * period
        if not start <= t < end:
            continue

        sample_time = np.array([t])
        positions = []
        for record in scenario.threats:
            trajectory = record.trajectory
            if not trajectory.t[0] <= t < trajectory.t[-1]:
                continue
            position = trajectory.sample(sample_time)[0, :3]
            positions.append((record.target_id, position))

        yield _scan_positions(t, positions, rng, config)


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
