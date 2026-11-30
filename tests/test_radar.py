import numpy as np
import pytest

from strawdome.physics import Trajectory
from strawdome.radar import RadarConfig, measure_trajectory, scan_scenario, track_trajectory
from strawdome.scenario import Scenario, ScenarioConfig, ThreatRecord
from strawdome.threats import make_threat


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


def test_missed_detections_and_noise_repeat_with_the_same_seed() -> None:
    scenario = make_scan_scenario((42, stationary(0.0, 30.0, (1.0, 2.0, 3.0))))
    config = RadarConfig(detection_probability=0.5)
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
    config = RadarConfig(max_range=1.0, detection_probability=0.0)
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
    ],
)
def test_rejects_invalid_config(options: dict) -> None:
    with pytest.raises(ValueError):
        RadarConfig(**options)
