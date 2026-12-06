import numpy as np
import pytest

from strawdome.physics import Trajectory
from strawdome.radar import (
    LiveRadar,
    RadarConfig,
    measure_trajectory,
    scan_scenario,
    track_trajectory,
)
from strawdome.scenario import Scenario, ScenarioConfig, ThreatRecord
from strawdome.threats import make_threat
from strawdome.world import WorldSnapshot


def straight_trajectory() -> Trajectory:
    times = np.arange(12.5, 73.0, 0.5)
    velocity = np.array([80.0, -30.0, 5.0])
    positions = np.array([100.0, -200.0, 300.0]) + (times - times[0])[:, None] * velocity
    states = np.column_stack((positions, np.tile(velocity, (len(times), 1))))
    return Trajectory(times, states)


def test_estimates_position_and_velocity_from_noisy_positions() -> None:
    trajectory = straight_trajectory()
    estimates = list(track_trajectory(trajectory, np.random.default_rng(1)))
    times = np.array([estimate.t for estimate in estimates])
    states = np.array([estimate.state for estimate in estimates])
    truth = trajectory.sample(times)

    np.testing.assert_allclose(times, trajectory.t[:-1])
    assert np.isfinite(states).all()
    assert np.sqrt(np.mean((states[20:, :3] - truth[20:, :3]) ** 2)) < 20.0
    np.testing.assert_allclose(states[-1, 3:], truth[-1, 3:], atol=10.0)


def test_estimates_do_not_use_true_velocity_or_future_positions() -> None:
    trajectory = straight_trajectory()
    changed_states = trajectory.states.copy()
    changed_states[:, 3:] = 999_999.0
    changed_states[40:, :3] += 100_000.0
    changed = Trajectory(trajectory.t.copy(), changed_states)

    a = list(track_trajectory(trajectory, np.random.default_rng(2)))
    b = list(track_trajectory(changed, np.random.default_rng(2)))
    np.testing.assert_array_equal(
        [estimate.state for estimate in a[:40]], [estimate.state for estimate in b[:40]]
    )


def make_scan_scenario(*flights: tuple[int, Trajectory]) -> Scenario:
    threat = make_threat("mortar", np.random.default_rng(1), aim_point=np.zeros(3), aim=False)
    return Scenario(
        0,
        ScenarioConfig(),
        np.zeros(3),
        [ThreatRecord(target_id, threat, trajectory, None) for target_id, trajectory in flights],
    )


def stationary(start: float, end: float, position: tuple[float, float, float]) -> Trajectory:
    return Trajectory(np.array([start, end]), np.tile([*position, 0.0, 0.0, 0.0], (2, 1)))


def test_live_radar_and_offline_scans_use_the_same_measurement_model() -> None:
    scenario = make_scan_scenario(
        (3, stationary(0.0, 1.0, (0.0, 0.0, 0.0))),
        (1, stationary(0.0, 1.0, (0.0, 25.0, 0.0))),
        (2, stationary(0.0, 1.0, (0.0, -25.0, 0.0))),
        (5, stationary(0.0, 1.0, (0.0, 110.0, 0.0))),
    )
    config = RadarConfig(max_range=100.0, edge_detection_probability=0.5, azimuth_width_deg=90.0)
    truth = {record.target_id: record.trajectory.states[0] for record in scenario.threats}
    snapshot = WorldSnapshot(t=0.0, threat_states=truth, interceptor_states={9: np.zeros(6)})

    online = LiveRadar(config, np.random.default_rng(2)).update(snapshot)
    offline = next(scan_scenario(scenario, np.random.default_rng(2), config))

    assert online is not None
    assert online.t == offline.t == 0.0
    assert [d.target_id for d in online.detections] == [d.target_id for d in offline.detections]
    assert [d.target_id for d in online.detections] == [3, 1]
    for live, batch in zip(online.detections, offline.detections, strict=True):
        assert live.measurement.t == snapshot.t
        np.testing.assert_array_equal(live.measurement.position, batch.measurement.position)


def test_live_radar_uses_one_current_snapshot_when_scan_ticks_are_skipped() -> None:
    radar = LiveRadar(RadarConfig(scan_period=0.5), np.random.default_rng(4))
    scans = [radar.update(WorldSnapshot(t, {}, {})) for t in (0.0, 0.49, 1.7, 1.7, 1.9, 2.0)]

    np.testing.assert_allclose([scan.t for scan in scans if scan is not None], [0.0, 1.7, 2.0])
    assert all(not scan.detections for scan in scans if scan is not None)


def test_scenario_scans_share_a_clock_and_keep_empty_scans() -> None:
    scenario = make_scan_scenario(
        (7, stationary(0.2, 1.5, (0.0, 0.0, 0.0))),
        (3, stationary(0.7, 2.0, (100.0, 0.0, 0.0))),
        (9, stationary(2.4, 3.0, (200.0, 0.0, 0.0))),
    )

    scans = list(scan_scenario(scenario, np.random.default_rng(2)))

    assert [scan.t for scan in scans] == [0.5, 1.0, 1.5, 2.0, 2.5]
    assert [[d.target_id for d in scan.detections] for scan in scans] == [[7], [7, 3], [3], [], [9]]
    assert all(d.measurement.t == scan.t for scan in scans for d in scan.detections)
    assert list(scan_scenario(make_scan_scenario(), np.random.default_rng(2))) == []


def test_visibility_uses_3d_distance_from_configured_radar_before_noise() -> None:
    scenario = make_scan_scenario(
        (0, stationary(0.0, 1.0, (12.0, 0.0, 5.0))),
        (1, stationary(0.0, 1.0, (12.0, 0.0, 5.1))),
    )
    config = RadarConfig(radar_position=(12.0, 0.0, 0.0), max_range=5.0)
    scans = list(scan_scenario(scenario, np.random.default_rng(2), config))

    assert [[d.target_id for d in scan.detections] for scan in scans] == [[0], [0]]
    assert all(
        not config.in_range(scan.detections[0].measurement.position) for scan in scans
    )  # The observed position may be outside the range boundary.


def test_detection_probability_interpolates_in_3d_up_to_the_range_limit() -> None:
    config = RadarConfig(
        radar_position=(1.0, 2.0, 3.0),
        max_range=100.0,
        detection_probability=0.9,
        edge_detection_probability=0.5,
    )

    assert config.coverage(np.array([1.0, 2.0, 3.0])) == ("visible", 0.9)
    visibility, probability = config.coverage(np.array([1.0, 32.0, 43.0]))
    assert visibility == "visible"
    assert probability == pytest.approx(0.7)
    assert config.coverage(np.array([1.0, 62.0, 83.0])) == ("visible", 0.5)
    assert config.coverage(np.array([1.0, 62.0, 84.0])) == ("out_of_range", 0.0)


def test_sector_includes_both_boundaries_across_north_and_points_directly_above() -> None:
    config = RadarConfig(
        radar_position=(100.0, -200.0, 20.0), azimuth_center_deg=350.0, azimuth_width_deg=60.0
    )
    for angle, expected in (
        (319.0, "out_of_sector"),
        (320.0, "visible"),
        (350.0, "visible"),
        (0.0, "visible"),
        (20.0, "visible"),
        (21.0, "out_of_sector"),
    ):
        radians = np.deg2rad(angle)
        position = np.array([100.0 + 500 * np.sin(radians), -200.0 + 500 * np.cos(radians), 20.0])
        assert config.coverage(position)[0] == expected
    assert config.coverage(np.array([100.0, -200.0, 500.0])) == ("visible", 1.0)


def test_scans_use_sector_and_range_dependent_probability_before_adding_noise() -> None:
    scenario = make_scan_scenario(
        (0, stationary(0.0, 1.0, (0.0, 0.0, 0.0))),
        (1, stationary(0.0, 1.0, (0.0, 100.0, 0.0))),
        (2, stationary(0.0, 1.0, (0.0, -10.0, 0.0))),
        (3, stationary(0.0, 1.0, (0.0, -101.0, 0.0))),
    )
    previous_config = RadarConfig(max_range=100.0)
    config = RadarConfig(max_range=100.0, edge_detection_probability=0.0, azimuth_width_deg=60.0)

    baseline = list(scan_scenario(scenario, np.random.default_rng(2), previous_config))
    filtered = list(scan_scenario(scenario, np.random.default_rng(2), config))

    assert [[d.target_id for d in scan.detections] for scan in baseline] == [[0, 1, 2]] * 2
    assert [[d.target_id for d in scan.detections] for scan in filtered] == [[0]] * 2
    assert config.coverage(np.array([0.0, 100.0, 0.0])) == ("visible", 0.0)
    assert config.coverage(np.array([0.0, -101.0, 0.0])) == ("out_of_range", 0.0)


@pytest.mark.parametrize("edge_probability", [None, 0.25])
def test_missed_detections_and_noise_repeat_with_the_same_seed(
    edge_probability: float | None,
) -> None:
    scenario = make_scan_scenario((42, stationary(0.0, 30.0, (1.0, 2.0, 3.0))))
    config = RadarConfig(
        max_range=10.0, detection_probability=0.5, edge_detection_probability=edge_probability
    )
    a = list(scan_scenario(scenario, np.random.default_rng(2), config))
    b = list(scan_scenario(scenario, np.random.default_rng(2), config))
    zero_probability = RadarConfig(detection_probability=0.0)
    empty_scans = list(scan_scenario(scenario, np.random.default_rng(2), zero_probability))

    assert len(empty_scans) == len(a) == 60
    assert not any(scan.detections for scan in empty_scans)
    assert 0 < sum(bool(scan.detections) for scan in a) < len(a)
    for left, right in zip(a, b, strict=True):
        assert left.t == right.t
        assert bool(left.detections) == bool(right.detections)
        if left.detections:
            np.testing.assert_array_equal(
                left.detections[0].measurement.position, right.detections[0].measurement.position
            )


def test_scan_visibility_settings_leave_single_trajectory_measurements_unchanged() -> None:
    trajectory = straight_trajectory()
    config = RadarConfig(
        max_range=1.0,
        detection_probability=0.0,
        edge_detection_probability=0.0,
        azimuth_width_deg=1.0,
    )
    baseline = list(measure_trajectory(trajectory, np.random.default_rng(2)))
    measurements = list(measure_trajectory(trajectory, np.random.default_rng(2), config))

    np.testing.assert_array_equal([m.t for m in measurements], [m.t for m in baseline])
    np.testing.assert_array_equal(
        [m.position for m in measurements], [m.position for m in baseline]
    )


@pytest.mark.parametrize(
    "options",
    [
        {"scan_period": 0.0},
        {"scan_period": float("nan")},
        {"position_std": -1.0},
        {"initial_velocity_std": 0.0},
        {"process_noise": -1.0},
        {"radar_position": (0.0, 0.0, float("nan"))},
        {"max_range": 0.0},
        {"max_range": float("inf")},
        {"detection_probability": -0.1},
        {"detection_probability": 1.1},
        {"detection_probability": float("nan")},
        {"edge_detection_probability": 0.5},
        {"max_range": 100.0, "edge_detection_probability": -0.1},
        {"max_range": 100.0, "detection_probability": 0.5, "edge_detection_probability": 0.6},
        {"max_range": 100.0, "edge_detection_probability": float("nan")},
        {"azimuth_center_deg": float("inf")},
        {"azimuth_width_deg": 0.0},
        {"azimuth_width_deg": 360.1},
        {"azimuth_width_deg": float("nan")},
    ],
)
def test_rejects_invalid_config(options: dict) -> None:
    with pytest.raises(ValueError):
        RadarConfig(**options)
