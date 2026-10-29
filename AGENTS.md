# AGENTS.md

Context for AI agents (and humans) working on this repo. Read this before changing anything.

## What this is

**The Straw Dome** is a university cyber-physical systems course project: a toy replica of
an Iron Dome-style short-range air defence system. A team of 4 students builds a pipeline:

1. **Simulation + synthetic data** (this repo, and *only* this): threats fly through a 3D
   world under physics, and the ground truth (true trajectories, impact points, labels) is
   exported.
2. **Radar** (another teammate): turns our ground-truth trajectories into noisy sensor
   measurements. Not part of this repo.
3. **Tracking / prediction** (another teammate): consumes radar measurements, reconstructs
   trajectories (e.g. a Kalman filter), predicts impact points.
4. **Decision** ("should we intercept?"): engage only threats predicted to land in a
   protected zone, the way the real system ignores rockets heading for open ground.
5. Interception / integration (not built yet).

The team are not domain experts. Prefer clear, well-commented, textbook-level models over
realism for its own sake, and explain the math when you add some. Everything here is
generic toy physics with made-up parameter values, not data about real weapons.

## Commands

The project uses `uv`. These commands work the same in bash and nushell (the main author uses nushell).

```
uv sync                                  # install deps into .venv
uv run pytest                            # tests
uv run ruff format .                     # format
uv run ruff check .                      # lint (use --fix for autofixes)
uv run ty check                          # typecheck
uv run strawdome generate -n 100 --seed 0 --out data   # write a dataset
uv run strawdome plot --seed 3           # 3D plot of one scenario (--save file.png for headless)
```

Before committing, run format, lint, ty and tests, and make sure all four are clean.

## Conventions

- SI units everywhere (m, s, kg, N). Angles are **radians** in code; a `_deg` suffix marks degrees.
- Frame: local flat-earth **ENU**, x = east, y = north, z = up, origin = centre of the
  defended area, ground at z = 0. Earth curvature and rotation are ignored.
- Compass angles (heading, bearing): 0 = north, clockwise, `atan2(dx, dy)`.
- A state is a 6-vector `[x, y, z, vx, vy, vz]` (numpy float64).
- All randomness goes through an explicitly passed `np.random.Generator`, so a seed reproduces
  a dataset exactly. Never use global `np.random.*` or `random`.
- Python 3.13, full type hints, ty-clean. Line length 100.

## Layout

```
src/strawdome/
  physics.py   gravity, exponential atmosphere, quadratic drag, RK4, simulate() -> Trajectory
  threats.py   threat models + PRESETS + make_threat() (random sampling, aim solving)
  scenario.py  salvo scenarios, protected zones, labels, dataset export
  plot.py      matplotlib 3D view
  cli.py       `strawdome` command
tests/         pytest; physics is checked against analytic solutions
```

## Physics models

- **Integration:** `simulate()` steps the equations of motion `dp/dt = v`, `dv/dt = a(t, state)`
  with fixed-step RK4 until z < 0, then interpolates the last sample onto z = 0.
- **`Ballistic`** (mortars, artillery rockets) is force-based:
  `a = g + F_drag/m (+ thrust/m along v during burn)`, with
  `F_drag = -1/2 rho(z) Cd A |v| v` and `rho(z) = 1.225 exp(-z/8500)`. Mass drops linearly
  during the burn. Unguided: aiming happens only at launch, where `solve_elevation()` bisects
  the launch angle to reach the aim point. A random aiming error is then added, so the shot
  can miss.
- **`Cruise`** (drones, cruise missiles) is kinematic: it computes a commanded velocity
  (hold cruise altitude, weave the heading sinusoidally towards the aim point, then dive at it)
  and accelerates towards that command with a first-order lag, `a = (v_cmd - v)/tau`,
  clipped to `max_accel`. This gives non-ballistic, "less straight" paths without modelling
  aerodynamics.
- To add a threat type, either add a `PRESETS` entry (same model, new parameter ranges) or
  subclass `Threat` and implement `initial_state()` and `acceleration()`.
  `make_threat()` and the scenario weights in `ScenarioConfig.kind_weights` need to know about it.

## Dataset format (the interface to the radar teammate)

`strawdome generate` writes two files:

- `truth.csv` is the main output, the ground truth: `scenario_id, target_id, t, x, y, z, vx, vy, vz`, sampled
  every 0.1 s plus the exact impact sample.
- `scenarios.jsonl` has one JSON object per scenario: the protected
  zones, and per threat `kind`, launch time/point, impact time/point, `hit_zone`
  (zone name or null) and the label **`is_threat`** (it lands in a protected zone).

Changing this format breaks teammates. Coordinate with them, and update this section.

## Scope and handoff

This repo owns the world only: physics, threats, protected zones, labels and the ground-truth
export. Sensing and tracking belong to other teammates; do not add radar models, measurement
noise or tracking logic here, and do not change the dataset format to suit a particular
downstream library without agreeing it with them.

Notes that may save them time when consuming our files (nothing here is implemented in code):

- **Angles:** compass bearings are 0 = north, clockwise. Libraries such as
  [Stone Soup](https://stonesoup.rtfd.io) measure bearing counterclockwise from the x (east)
  axis, so `bearing = pi/2 - compass_bearing`.
- **State order:** ours is `[x, y, z, vx, vy, vz]`; Stone Soup uses `[x, vx, y, vy, z, vz]`.
- **Motion model:** targets are not constant-velocity. Ballistic ones feel gravity and drag, and
  rockets accelerate during the burn, so a plain constant-velocity Kalman filter will lag.
- Trajectories are sampled every 0.1 s in `truth.csv`; interpolate if a different scan rate
  is needed.

## Known limitations / possible next steps

- Generation is pure Python, roughly 0.5 s per scenario (drones are the slow part, since their
  flights are long). Vectorise or parallelise if large datasets are needed.
- No interceptor model yet. The planned next step is an interceptor with proportional navigation
  so the loop can close.
- Possible realism additions: wind, earth curvature, more manoeuvring threat types.
