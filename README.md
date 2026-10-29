# The Straw Dome

A toy Iron Dome for a cyber-physical systems course. This part simulates threats flying
in 3D under gravity and drag and writes labelled ground-truth datasets (true trajectories
and impact labels). Sensing (radar) and tracking belong to other parts of the project.

```
uv sync
uv run strawdome plot --seed 3
uv run strawdome generate -n 100 --out data
```

See [AGENTS.md](AGENTS.md) for the models, conventions and the dataset format.
