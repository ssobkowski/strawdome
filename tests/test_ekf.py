from __future__ import annotations

import numpy as np

from strawdome.prediction.ekf import (
    EkfConfig,
    derivative,
    ekf_config_for_kind,
    jacobian,
    track_ekf,
)
from strawdome.prediction.predictor import PredictorConfig, predict
from strawdome.radar import measure_trajectory
from strawdome.scenario import DEFAULT_ZONES
from strawdome.threats import make_threat


def test_ekf_config_for_kind_priors() -> None:
    mortar_cfg = ekf_config_for_kind("mortar", position_std=15.0, wind=(1.0, -2.0, 0.0))
    assert mortar_cfg.motion == "ballistic"
    assert mortar_cfg.beta0 == 2.8e-4
    assert mortar_cfg.beta_std == 5.0e-5
    assert mortar_cfg.position_std == 15.0
    assert mortar_cfg.wind == (1.0, -2.0, 0.0)

    short_cfg = ekf_config_for_kind("rocket_short")
    assert short_cfg.motion == "ballistic"
    assert short_cfg.beta0 == 2.0e-4
    assert short_cfg.beta_std == 1.2e-4

    long_cfg = ekf_config_for_kind("rocket_long")
    assert long_cfg.motion == "ballistic"
    assert long_cfg.beta0 == 1.25e-4
    assert long_cfg.beta_std == 3.0e-5

    for cruise_kind in ("drone", "cruise_missile"):
        cfg = ekf_config_for_kind(cruise_kind)
        assert cfg.motion == "cruise"
        assert cfg.cruise_accel_noise == 0.5


def test_predictor_config_defaults() -> None:
    cfg = PredictorConfig()
    assert cfg.cruise_window == 75.0
    assert cfg.fast_cruise_window == 40.0
    assert cfg.dive_confirm == 1.5
    assert cfg.dive_imminent == 2.5


def test_jacobian_matches_finite_differences() -> None:
    s = np.array([1000.0, -500.0, 2500.0, 180.0, -90.0, 120.0, 2.0e-4])
    wind = np.array([4.0, -3.0, 0.0])
    analytic = jacobian(s, wind)
    eps = 1e-6
    numeric = np.zeros_like(analytic)
    for i in range(len(s)):
        step = eps * max(1.0, abs(s[i])) if i != 6 else 1e-8
        e = np.zeros_like(s)
        e[i] = step
        numeric[:, i] = (derivative(s + e, wind) - derivative(s - e, wind)) / (2 * step)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-6)


def test_ekf_and_predictor_track_rocket_long() -> None:
    rng = np.random.default_rng(7)
    zone = DEFAULT_ZONES[0]
    aim = np.array([zone.center[0], zone.center[1], 0.0])
    wind = np.array([3.0, -2.0, 0.0])
    trajectory = make_threat("rocket_long", rng, aim_point=aim, wind=wind).fly()
    cfg = ekf_config_for_kind("rocket_long", wind=(3.0, -2.0, 0.0))
    estimates = list(track_ekf(measure_trajectory(trajectory, rng), cfg))
    mid = estimates[len(estimates) // 2]
    pred = predict(mid, DEFAULT_ZONES, history=estimates[: len(estimates) // 2 + 1])
    err = float(np.linalg.norm(pred.impact_point[:2] - trajectory.impact_point[:2]))
    assert err < 500.0
    assert EkfConfig().beta0 == 1.8e-4
