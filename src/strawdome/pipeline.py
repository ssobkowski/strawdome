from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from strawdome.classification.classifier import classify
from strawdome.prediction.ekf import EkfConfig, EkfEstimate, motion_for_kind, track_ekf
from strawdome.prediction.predictor import Prediction, predict
from strawdome.radar import Measurement, RadarConfig, scan_scenario
from strawdome.scenario import Scenario


@dataclass(frozen=True)
class Track:
    target_id: int
    measurements: list[Measurement]
    kind: str
    probabilities: dict[str, float]
    estimates: list[EkfEstimate]
    predictions: list[Prediction]


def group_detections(
    scenario: Scenario, rng: np.random.Generator, radar_config: RadarConfig
) -> dict[int, list[Measurement]]:
    measurements_by_id: dict[int, list[Measurement]] = defaultdict(list)
    for scan in scan_scenario(scenario, rng, radar_config):
        for detection in scan.detections:
            measurements_by_id[detection.target_id].append(detection.measurement)
    return dict(measurements_by_id)


def classify_track(
    model: RandomForestClassifier, measurements: list[Measurement], window: float
) -> dict[str, float]:
    t0 = measurements[0].t
    selected = [m for m in measurements if m.t - t0 <= window]
    if len(selected) < 3:
        selected = measurements[:3]
    return classify(model, selected)


def track_scenario(
    scenario: Scenario,
    model: RandomForestClassifier,
    rng: np.random.Generator,
    radar_config: RadarConfig | None = None,
    classify_window: float = 10.0,
) -> dict[int, Track]:
    radar_config = radar_config or RadarConfig()
    tracks = {}
    for target_id, measurements in group_detections(scenario, rng, radar_config).items():
        if len(measurements) < 3:
            continue
        probabilities = classify_track(model, measurements, classify_window)
        kind = max(probabilities, key=probabilities.get)
        config = EkfConfig(
            motion=motion_for_kind(kind),
            position_std=radar_config.position_std,
            wind=tuple(float(w) for w in scenario.wind),
        )
        estimates = list(track_ekf(measurements, config))
        predictions = [
            predict(e, scenario.config.zones, history=estimates[: i + 1])
            for i, e in enumerate(estimates)
        ]
        tracks[target_id] = Track(
            target_id, measurements, kind, probabilities, estimates, predictions
        )
    return tracks
