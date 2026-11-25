# The Straw Dome

A toy Iron Dome for a cyber-physical systems course.

```
uv sync
uv run strawdome plot --seed 3
uv run strawdome generate -n 100 --out data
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
This version observes one object without missed detections or false alarms.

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
