# The Straw Dome

A toy Iron Dome for a cyber-physical systems course.

```
uv sync
uv run strawdome plot --seed 3
uv run strawdome generate -n 100 --out data
```

### Live 3D view (Rerun backend)

```bash
uv sync --extra rerun
uv run --extra rerun strawdome live --view rerun --seconds 60 --speed 3
```

Single-object radar example (NumPy measurements and a Stone Soup Kalman filter):

```
uv run python examples/radar.py
```

`strawdome.radar.track_trajectory(trajectory, rng, config)` yields `RadarEstimate`
objects with scenario time `t` and estimated `state = [x, y, z, vx, vy, vz]` in SI units.
It samples noisy positions every 0.5 s by default, from launch until before the end of flight.
`RadarConfig` controls the scan period and noise parameters.
Velocity starts at zero with high uncertainty and settles over the first few measurements.
The constant-velocity model is a first approximation for accelerating objects.
`measure_trajectory` and the optional linear tracker keep their original one-object
sampling, with the scan clock starting at launch.

To inspect radar coverage and position errors for multiple simulated objects:

```bash
uv run python examples/radar_scenario.py --max-range 12000 --detection-probability 0.85
```

Use `--save radar.png` to save the figure. The demo distinguishes detections, missed
scans within coverage, and scans outside the range or horizontal sector. It reports
time from launch to first detection and the longest interval between consecutive
detections for each target.

`scan_scenario(scenario, rng, config)` yields `RadarScan` objects on a common clock
anchored at scenario time zero. It emits every tick from the earliest launch to before
the last flight ends, including empty scans. It checks each airborne object's 3D
distance from `RadarConfig.radar_position` against `max_range` and the azimuth against
the horizontal sector. `azimuth_center_deg` is measured clockwise from north and
`azimuth_width_deg` is the full sector width. Within coverage the probability is
`detection_probability`, or interpolates towards `edge_detection_probability` at
`max_range` when the edge value is provided. The library defaults are unlimited range,
360-degree coverage and certain detection. Detected positions use the existing Gaussian
position noise and stay in the shared ENU coordinate frame.

Each `RadarDetection` contains a simulator `target_id` and an unchanged `Measurement`
with `t` and `position`. IDs are local to the scenario. To feed the EKF or classifier,
group `detection.measurement` by `detection.target_id` in scan order. Keep the original
timestamps and pass each object's measurements separately. The EKF needs two measurements
to start. The classifier's quadratic fit needs at least three distinct measurement times.

In live mode, `LiveRadar(config, rng)` consumes `WorldSnapshot` instances from a
`LiveSession`. It shares the range, sector, detection and noise model with the batch
scanner, sampling only the active positions in the current snapshot. Its `update`
method returns `None` between scan ticks and a `RadarScan` on a scan tick, even when
that scan has zero detections. If a physics step crosses several scan ticks, the
radar emits one scan at the snapshot's actual time and skips the elapsed ticks.
`scan_period` is measured in simulation seconds. `LiveSession` controls how quickly
simulation time advances relative to wall-clock time.

## Predictor

`src/strawdome/prediction/predictor.py` is a simple predictor based on RadarEstimate implemented in `src/strawdome/radar.py`.

`src/strawdome/prediction/ekf.py` is an extended Kalman filter fed with raw radar measurements from
`strawdome.radar.measure_trajectory`. Its state is `[x, y, z, vx, vy, vz, beta]`: it uses gravity and
air drag in its motion model and estimates the drag coefficient `beta = Cd * A / m` of each threat.
`predict` uses that `beta` when it gets an `EkfEstimate`.

`EkfConfig(wind=...)` passes a known wind (e.g. `Scenario.wind`); drag uses velocity relative to the air.
Wind is not estimated: its effect on acceleration is far below radar noise, so it is unobservable.

`EkfConfig(motion="cruise")` switches to a constant-velocity model for drones and cruise missiles
(`motion_for_kind(kind)` picks it from the threat kind, e.g. the classifier output). For those,
`predict` extrapolates a straight line and reports the first protected zone the ground track
crosses, or the ground hit if the threat is already diving.

### How to use

There is `examples/predictor.py` which shows how predictor handles threat movement prediction.

```bash
uv run python examples/predictor.py
    --kind <mortar, rocket_short, rocket_long, drone, cruise_missile>
    --wind <wx> <wy>
    --filter <ekf, radar>
    --seed <integer>
    --save <string>.png
```

Example:

```bash
uv run python examples/predictor.py
    --kind rocket_short
    --seed 3
    --filter ekf
    --wind 8 5
    --save out.png
```

## Classifier

Classifier uses RandomForestClassifier model to classify threat type by features (velocity, z velocity, acceleration, acceleration without gravity, measure time).

### How to use

```bash
uv run python examples/classifier.py
    --retrain
    --model <path/to/model.joblib>
```

## Pipeline

### How to run example

```bash
uv run python examples/scenario_tracking.py
    --seed SEED
    --radar-seed RADAR_SEED
    --max-range MAX_RANGE
    --detection-probability DETECTION_PROBABILITY
    --model MODEL
    --salvo-size MIN MAX
```
