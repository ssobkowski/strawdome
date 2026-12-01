from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier

from strawdome.physics import GRAVITY, Vec
from strawdome.radar import Measurement, measure_trajectory
from strawdome.threats import PRESETS, make_threat

KINDS = tuple(PRESETS)
WINDOWS = (1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0)
N_FEATURES = 7


def extract_features(measurements: Sequence[Measurement]) -> Vec:
    t_end = measurements[-1].t
    t = np.array([m.t - t_end for m in measurements])
    positions = np.array([m.position for m in measurements])
    c2, c1, _ = np.polyfit(t, positions, 2)
    velocity, accel = c1, 2 * c2
    return np.array(
        [
            np.linalg.norm(velocity), # prędkość
            velocity[2], # prędkość w osi Z (jak wysoko zagrożenie leci)
            np.linalg.norm(accel), # przyspieszenie
            np.linalg.norm(accel - GRAVITY), # przyspieszenie minus grawitacja (czy zagrożenie przyspiesza w dół szybciej niż grawitacja)
            t_end - measurements[0].t, # czas trwania pomiarów
            positions[-1, 2] - positions[0, 2], # zmiana wysokości
            positions[:, 2].max(), # maksymalna wysokość
        ]
    )


def random_wind(rng: np.random.Generator, max_speed: float = 8.0) -> Vec:
    """Poziomy wiatr jak w ScenarioConfig.wind_speed: losowa prędkość i kierunek."""
    direction = rng.uniform(0, 2 * np.pi)
    return rng.uniform(0, max_speed) * np.array([np.sin(direction), np.cos(direction), 0.0])


def make_sample(kind: str, rng: np.random.Generator) -> list[Vec]:
    trajectory = make_threat(
        kind, rng, aim_point=np.zeros(3), wind=random_wind(rng), aim=False
    ).fly()
    measurements = list(measure_trajectory(trajectory, rng))
    last_start = max(1, len(measurements) - 20)
    start = 0 if rng.random() < 0.5 else int(rng.integers(0, last_start))
    features = []
    for window in WINDOWS:
        t0 = measurements[start].t
        selected = [m for m in measurements[start:] if m.t - t0 <= window]
        if selected[-1].t - t0 < window:
            break
        features.append(extract_features(selected))
    return features


def make_dataset(
    n_per_kind: int, rng: np.random.Generator, n_jobs: int = -1
) -> tuple[Vec, Vec]:
    kinds = [kind for kind in KINDS for _ in range(n_per_kind)]
    samples = Parallel(n_jobs=n_jobs)(
        delayed(make_sample)(kind, r) for kind, r in zip(kinds, rng.spawn(len(kinds)), strict=True)
    )
    features = [f for sample in samples for f in sample]
    labels = [kind for kind, sample in zip(kinds, samples, strict=True) for _ in sample]
    return np.array(features), np.array(labels)


def train(features: Vec, labels: Vec) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=200, random_state=0).fit(features, labels)


def save_model(model: RandomForestClassifier, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path) -> RandomForestClassifier:
    return joblib.load(path)


def classify(
    model: RandomForestClassifier, measurements: Sequence[Measurement]
) -> dict[str, float]:
    probabilities = model.predict_proba([extract_features(measurements)])[0]
    return {str(k): float(p) for k, p in zip(model.classes_, probabilities, strict=True)}
