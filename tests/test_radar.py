import numpy as np
import pytest

from strawdome.physics import Trajectory
from strawdome.radar import RadarConfig, track_trajectory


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


@pytest.mark.parametrize(
    "options",
    [
        {"scan_period": 0.0},
        {"scan_period": float("nan")},
        {"position_std": -1.0},
        {"initial_velocity_std": 0.0},
        {"process_noise": -1.0},
    ],
)
def test_rejects_invalid_config(options: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        RadarConfig(**options)
