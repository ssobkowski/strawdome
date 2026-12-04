from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Protocol

import numpy as np

from strawdome.physics import Vec
from strawdome.radar import Measurement, RadarConfig, RadarDetection, RadarScan
from strawdome.threats import Threat
from strawdome.world import World, WorldEvent, WorldSnapshot

type Observer = Callable[[World, WorldSnapshot], None]
type FrameObserver = Callable[[WorldSnapshot], None]


class WorldSetup(Protocol):
    @property
    def wind(self) -> Vec: ...

    @property
    def threats(self) -> Iterable[Threat]: ...


def scan_snapshot(
    snapshot: WorldSnapshot,
    config: RadarConfig | None,
    rng: np.random.Generator,
) -> RadarScan:
    cfg = config or RadarConfig()
    detections: list[RadarDetection] = []
    for target_id, position in snapshot.active_threat_positions.items():
        _, probability = cfg.coverage(position)
        if probability <= 0.0 or rng.random() >= probability:
            continue
        noisy = position + rng.normal(0.0, cfg.position_std, size=3)
        detections.append(RadarDetection(target_id, Measurement(snapshot.t, noisy)))
    return RadarScan(snapshot.t, tuple(detections))


class LiveSession:
    def __init__(self, world: World, *, dt: float = 0.05, t_max: float = 600.0) -> None:
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        if not math.isfinite(t_max) or t_max <= 0.0:
            raise ValueError("t_max must be finite and positive")
        self.world = world
        self.dt = dt
        self.t_max = t_max
        self._event_cursor = len(world.timeline)

    @classmethod
    def from_threats(
        cls,
        threats: Iterable[Threat],
        *,
        wind: Vec | None = None,
        kill_radius: float = 30.0,
        dt: float = 0.05,
        t_max: float = 600.0,
    ) -> LiveSession:
        world = World.from_threats(threats, wind=wind, kill_radius=kill_radius)
        return cls(world, dt=dt, t_max=t_max)

    @classmethod
    def from_setup(
        cls,
        setup: WorldSetup,
        *,
        kill_radius: float = 30.0,
        dt: float = 0.05,
        t_max: float = 600.0,
    ) -> LiveSession:
        return cls.from_threats(
            setup.threats,
            wind=setup.wind,
            kill_radius=kill_radius,
            dt=dt,
            t_max=t_max,
        )

    @property
    def t(self) -> float:
        return self.world.t

    @property
    def active(self) -> bool:
        return self.world.has_active() and self.t < self.t_max

    def snapshot(self, events: Sequence[WorldEvent] = ()) -> WorldSnapshot:
        return self.world.snapshot(events)

    def step(self, observer: Observer | None = None) -> WorldSnapshot:
        if not self.active:
            return self.snapshot()
        if observer is not None:
            observer(self.world, self.snapshot())
        self.world.step(self.dt)
        events = self.world.timeline[self._event_cursor :]
        self._event_cursor = len(self.world.timeline)
        return self.snapshot(events)

    def frames(
        self,
        *,
        speed: float | None = None,
        on_tick: Observer | None = None,
        max_steps: int | None = None,
    ) -> Iterator[WorldSnapshot]:
        if speed is not None and (not math.isfinite(speed) or speed <= 0.0):
            raise ValueError("speed must be finite and positive")
        if max_steps is not None and max_steps < 0:
            raise ValueError("max_steps cannot be negative")

        origin = time.monotonic()
        steps = 0
        while self.active and (max_steps is None or steps < max_steps):
            steps += 1
            if speed is not None:
                deadline = origin + steps * self.dt / speed
                remaining = deadline - time.monotonic()
                if remaining > 0.0:
                    time.sleep(remaining)
            yield self.step(on_tick)

    def run(
        self,
        *,
        speed: float | None = None,
        on_tick: Observer | None = None,
        on_frame: FrameObserver | None = None,
        max_steps: int | None = None,
    ) -> WorldSnapshot:
        """Consume all frames and return the final snapshot."""
        final = self.snapshot()
        for final in self.frames(speed=speed, on_tick=on_tick, max_steps=max_steps):
            if on_frame is not None:
                on_frame(final)
        return final
