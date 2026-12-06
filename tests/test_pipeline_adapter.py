"""Test publicznego przejścia z pipeline'u do modułu działka."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import numpy as np

from strawdome.physics import Trajectory
from strawdome.pipeline import Track
from strawdome.pipeline_adapter import przygotuj_pakiet_prognoz
from strawdome.prediction.ekf import EkfEstimate
from strawdome.prediction.predictor import Prediction
from strawdome.scenario import Scenario


def test_adapter_tworz_pakiet_prognoz_dla_sterownika() -> None:
    stany = np.array(
        [
            [100.0, 0.0, 100.0, 0.0, 0.0, 0.0],
            [100.0, 0.0, 100.0, 0.0, 0.0, 0.0],
        ]
    )
    tor = Trajectory(np.array([2.0, 5.0]), stany)
    predykcja = Prediction(tor, cast(np.ndarray, np.array([100.0, 0.0, 100.0])), 5.0, "city")
    track = Track(
        target_id=7,
        measurements=[],
        kind="rocket_short",
        probabilities={"rocket_short": 1.0},
        estimates=[cast(EkfEstimate, SimpleNamespace(t=2.0))],
        predictions=[predykcja],
    )

    pakiet = przygotuj_pakiet_prognoz(cast(Scenario, None), {7: track})

    assert pakiet.czas == 2.0
    assert len(pakiet.prognozy) == 1
    assert pakiet.prognozy[0].cel_id == 7
    assert pakiet.prognozy[0].strefa == "city"
    assert pakiet.pominiete_cele == ()
