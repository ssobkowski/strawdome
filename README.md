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
