"""Offline scenario setup"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from strawdome.physics import Trajectory, Vec
from strawdome.threats import PRESETS, Threat, make_threat


@dataclass(frozen=True)
class ProtectedZone:
    name: str
    center: tuple[float, float]  # (x, y) [m]
    radius: float  # [m]

    def contains(self, point: Vec) -> bool:
        return math.hypot(point[0] - self.center[0], point[1] - self.center[1]) <= self.radius


DEFAULT_ZONES = (
    ProtectedZone("city", (0.0, 0.0), 3_000.0),
    ProtectedZone("town_north", (4_000.0, 12_000.0), 1_500.0),
    ProtectedZone("airbase", (-8_000.0, -5_000.0), 1_000.0),
)


@dataclass(frozen=True)
class ScenarioConfig:
    zones: tuple[ProtectedZone, ...] = DEFAULT_ZONES
    kind_weights: dict[str, float] = field(
        default_factory=lambda: {
            "mortar": 1.0,
            "rocket_short": 3.0,
            "rocket_long": 2.0,
            "drone": 1.0,
            "cruise_missile": 0.5,
        }
    )
    salvo_size: tuple[int, int] = (1, 5)  # inclusive
    salvo_duration: float = 30.0  # launches spread over this many seconds
    p_aim_at_zone: float = 0.6  # chance a threat is aimed inside a zone (it may still miss)
    open_area_radius: float = 20_000.0  # other aim points are uniform in this disc
    attacker_sector: tuple[float, float] = (0.0, 2 * math.pi)  # bearings launches come from
    wind_speed: tuple[float, float] = (0.0, 8.0)  # [m/s], poziomy, losowy kierunek


@dataclass
class ThreatRecord:
    target_id: int
    threat: Threat
    trajectory: Trajectory
    hit_zone: str | None

    @property
    def is_threat(self) -> bool:
        return self.hit_zone is not None


@dataclass
class Scenario:
    scenario_id: int
    config: ScenarioConfig
    wind: Vec
    threats: list[ThreatRecord]


@dataclass(frozen=True)
class ScenarioSetup:
    scenario_id: int
    config: ScenarioConfig
    wind: Vec
    threats: tuple[Threat, ...]


def _uniform_in_disc(rng: np.random.Generator, center: tuple[float, float], radius: float) -> Vec:
    r = radius * math.sqrt(rng.random())
    a = rng.uniform(0, 2 * math.pi)
    return np.array([center[0] + r * math.sin(a), center[1] + r * math.cos(a), 0.0])


def generate_scenario_setup(
    scenario_id: int, rng: np.random.Generator, config: ScenarioConfig | None = None
) -> ScenarioSetup:
    config = config or ScenarioConfig()
    kinds = list(config.kind_weights)
    weights = np.array([config.kind_weights[k] for k in kinds])
    for k in kinds:
        if k not in PRESETS:
            raise ValueError(f"unknown threat kind {k!r}")

    wind_dir = float(rng.uniform(0, 2 * math.pi))
    wind = float(rng.uniform(*config.wind_speed)) * np.array(
        [math.sin(wind_dir), math.cos(wind_dir), 0.0]
    )  # jeden wiatr na cały scenariusz
    n = int(rng.integers(config.salvo_size[0], config.salvo_size[1] + 1))
    launch_bearing = float(rng.uniform(*config.attacker_sector))  # one launch area per salvo
    threats: list[Threat] = []
    for _ in range(n):
        kind = str(rng.choice(kinds, p=weights / weights.sum()))
        if rng.random() < config.p_aim_at_zone:
            zone = config.zones[int(rng.integers(len(config.zones)))]
            aim = _uniform_in_disc(rng, zone.center, zone.radius)
        else:
            aim = _uniform_in_disc(rng, (0.0, 0.0), config.open_area_radius)
        threats.append(
            make_threat(
                kind,
                rng,
                aim_point=aim,
                launch_time=float(rng.uniform(0, config.salvo_duration)),
                launch_bearing=launch_bearing + float(rng.normal(0, math.radians(10))),
                wind=wind,
            )
        )

    return ScenarioSetup(scenario_id, config, wind, tuple(threats))


def scenario_from_setup(setup: ScenarioSetup) -> Scenario:
    records: list[ThreatRecord] = []
    for target_id, threat in enumerate(setup.threats):
        traj = threat.fly()
        hit = next(
            (z.name for z in setup.config.zones if z.contains(traj.impact_point)),
            None,
        )
        records.append(ThreatRecord(target_id, threat, traj, hit))
    return Scenario(setup.scenario_id, setup.config, setup.wind, records)


def generate_scenario(
    scenario_id: int, rng: np.random.Generator, config: ScenarioConfig | None = None
) -> Scenario:
    return scenario_from_setup(generate_scenario_setup(scenario_id, rng, config))


def generate_dataset(n: int, seed: int = 0, config: ScenarioConfig | None = None) -> list[Scenario]:
    rng = np.random.default_rng(seed)
    return [generate_scenario(i, rng, config) for i in range(n)]


def _round(v: Vec | tuple[float, ...]) -> list[float]:
    return [round(float(x), 3) for x in v]


def write_dataset(scenarios: list[Scenario], out_dir: Path, truth_period: float = 0.1) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (
        (out_dir / "scenarios.jsonl").open("w") as meta_f,
        (out_dir / "truth.csv").open("w", newline="") as truth_f,
    ):
        truth_w = csv.writer(truth_f)
        truth_w.writerow(["scenario_id", "target_id", "t", "x", "y", "z", "vx", "vy", "vz"])

        for sc in scenarios:
            meta = {
                "scenario_id": sc.scenario_id,
                "wind": _round(sc.wind),
                "zones": [
                    {"name": z.name, "center": list(z.center), "radius": z.radius}
                    for z in sc.config.zones
                ],
                "threats": [
                    {
                        "target_id": r.target_id,
                        "kind": r.threat.kind,
                        "launch_time": round(r.threat.launch_time, 3),
                        "launch_point": _round(r.threat.launch_point),
                        "impact_time": round(r.trajectory.impact_time, 3),
                        "impact_point": _round(r.trajectory.impact_point),
                        "landed": r.trajectory.landed,
                        "hit_zone": r.hit_zone,
                        "is_threat": r.is_threat,
                    }
                    for r in sc.threats
                ],
            }
            meta_f.write(json.dumps(meta) + "\n")

            for r in sc.threats:
                tr = r.trajectory
                times = np.append(np.arange(tr.t[0], tr.t[-1], truth_period), tr.t[-1])
                for t, s in zip(times.tolist(), tr.sample(times).tolist(), strict=True):
                    truth_w.writerow(
                        [sc.scenario_id, r.target_id, f"{t:.3f}", *(f"{x:.2f}" for x in s)]
                    )
