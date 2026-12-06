"""Real-time world"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from strawdome.physics import Phase, Trajectory, Vec, step_phases
from strawdome.threats import Mortar, Threat


def closest_approach(p0: Vec, p1: Vec, q0: Vec, q1: Vec) -> tuple[float, float]:
    d0 = p0 - q0
    dv = (p1 - p0) - (q1 - q0)
    denom = float(np.dot(dv, dv))
    u = float(np.clip(-np.dot(d0, dv) / denom, 0.0, 1.0)) if denom > 1e-12 else 0.0
    return u, float(np.linalg.norm(d0 + u * dv))


@dataclass(frozen=True)
class InterceptorConfig:
    mass: float = 1.0  # [kg]
    diameter: float = 0.03  # [m]
    cd: float = 0.25
    kill_radius: float = 30.0  # [m]
    t_max: float = 60.0  # [s]


@dataclass(frozen=True)
class HitEvent:
    shot_id: int
    target_id: int
    time: float
    hit: bool
    point: Vec
    min_distance: float


class EventKind(StrEnum):
    THREAT_LAUNCH = "threat_launch"
    THREAT_IMPACT = "threat_impact"
    THREAT_EXPIRED = "threat_expired"
    INTERCEPTOR_LAUNCH = "interceptor_launch"
    HIT = "hit"
    MISS = "miss"


@dataclass(frozen=True)
class WorldEvent:
    kind: EventKind
    time: float
    body_id: int
    target_id: int | None = None
    point: Vec | None = None
    min_distance: float = math.inf

    @property
    def hit(self) -> bool:
        return self.kind == EventKind.HIT


@dataclass(frozen=True)
class WorldSnapshot:
    t: float
    threat_states: dict[int, Vec]
    interceptor_states: dict[int, Vec]
    events: tuple[WorldEvent, ...] = ()

    @property
    def active_threat_positions(self) -> dict[int, Vec]:
        return {tid: state[:3].copy() for tid, state in self.threat_states.items()}


@dataclass(frozen=True)
class Motion:
    p0: Vec
    p1: Vec
    done: bool
    elapsed: float


@dataclass
class Body:
    body_id: int
    model: Threat
    phases: list[Phase]
    target_id: int | None = None  # set for interceptors
    state: Vec | None = None
    active: bool = False
    dead: bool = False
    min_distance: float = math.inf
    history_t: list[float] = field(default_factory=list)
    history_s: list[Vec] = field(default_factory=list)

    @property
    def pos(self) -> Vec:
        assert self.state is not None
        return self.state[:3]

    @property
    def trajectory(self) -> Trajectory:
        if not self.history_t:
            s0 = self.model.initial_state()
            return Trajectory(np.array([self.model.launch_time]), np.array([s0]))
        return Trajectory(np.array(self.history_t), np.array(self.history_s))

    def spawn(self) -> None:
        self.state = np.asarray(self.model.initial_state(), dtype=float)
        self.active = True
        self.history_t.append(self.model.launch_time)
        self.history_s.append(self.state.copy())

    def step(self, world_t: float, dt: float) -> Motion:
        assert self.state is not None
        prev_s = self.state
        flight_t = world_t - self.model.launch_time
        new_flight_t, new_s, done = step_phases(self.phases, flight_t, prev_s, dt)
        self.state = new_s
        self.history_t.append(self.model.launch_time + new_flight_t)
        self.history_s.append(new_s.copy())
        if done:
            self.active = False
            self.dead = True
        return Motion(
            p0=prev_s[:3].copy(),
            p1=new_s[:3].copy(),
            done=done,
            elapsed=max(0.0, new_flight_t - flight_t),
        )


class World:
    def __init__(self, *, wind: Vec | None = None, kill_radius: float = 30.0) -> None:
        self.t: float = 0.0
        self.wind: Vec = np.zeros(3) if wind is None else np.asarray(wind, dtype=float)
        self.kill_radius = kill_radius
        self.threats: dict[int, Body] = {}
        self.interceptors: dict[int, Body] = {}
        self.events: list[HitEvent] = []
        self.timeline: list[WorldEvent] = []

    @classmethod
    def from_threats(
        cls,
        threats: Iterable[Threat],
        *,
        wind: Vec | None = None,
        kill_radius: float = 30.0,
    ) -> World:
        world = cls(wind=wind, kill_radius=kill_radius)
        for target_id, threat in enumerate(threats):
            world.add_threat(target_id, threat)
        return world

    def add_threat(self, target_id: int, threat: Threat) -> None:
        if target_id in self.threats:
            raise ValueError(f"threat id {target_id} is already present")
        if threat.launch_time + 1e-9 < self.t:
            raise ValueError("cannot add a threat whose launch time is in the world's past")
        self.threats[target_id] = Body(
            body_id=target_id,
            model=threat,
            phases=threat.phases(),
        )

    def spawn_interceptor(
        self,
        *,
        shot_id: int,
        target_id: int,
        launch_point: Vec,
        velocity: Vec,
        launch_time: float | None = None,
        config: InterceptorConfig | None = None,
    ) -> Body:
        if shot_id in self.interceptors:
            raise ValueError(f"shot id {shot_id} is already present")
        cfg = config or InterceptorConfig(kill_radius=self.kill_radius)
        v = np.asarray(velocity, dtype=float)
        speed = float(np.linalg.norm(v))
        horiz = math.hypot(v[0], v[1])
        heading = math.atan2(v[0], v[1])
        elevation = math.atan2(v[2], horiz)

        shell = Mortar(
            kind="interceptor",
            launch_point=np.asarray(launch_point, dtype=float),
            launch_time=self.t if launch_time is None else launch_time,
            heading=heading,
            elevation=elevation,
            launch_speed=speed,
            mass=cfg.mass,
            diameter=cfg.diameter,
            cd=cfg.cd,
            wind=self.wind,
            t_max=cfg.t_max,
        )
        body = Body(
            body_id=shot_id,
            model=shell,
            phases=shell.phases(),
            target_id=target_id,
        )
        body.spawn()
        self.interceptors[shot_id] = body
        self.timeline.append(
            WorldEvent(
                kind=EventKind.INTERCEPTOR_LAUNCH,
                time=self.t,
                body_id=shot_id,
                target_id=target_id,
                point=body.pos.copy(),
            )
        )
        return body

    def active_threats(self) -> dict[int, Vec]:
        return {tid: b.pos.copy() for tid, b in self.threats.items() if b.active}

    def active_threat_states(self) -> dict[int, Vec]:
        return {
            tid: b.state.copy()
            for tid, b in self.threats.items()
            if b.active and b.state is not None
        }

    def snapshot(self, events: Sequence[WorldEvent] = ()) -> WorldSnapshot:
        return WorldSnapshot(
            t=self.t,
            threat_states=self.active_threat_states(),
            interceptor_states={
                sid: b.state.copy()
                for sid, b in self.interceptors.items()
                if b.active and b.state is not None
            },
            events=tuple(events),
        )

    def has_active(self) -> bool:
        return any(not b.dead for b in self.threats.values()) or any(
            not b.dead for b in self.interceptors.values()
        )

    def step(self, dt: float) -> list[HitEvent]:
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        t_start = self.t
        t_end = t_start + dt
        boundaries = {t_start, t_end}
        for body in self.threats.values():
            launch = body.model.launch_time
            if not body.active and not body.dead and t_start < launch < t_end:
                boundaries.add(launch)

        world_events: list[WorldEvent] = []
        hit_events: list[HitEvent] = []
        for start, end in itertools.pairwise(sorted(boundaries)):
            world_events.extend(self._spawn_due(start))
            interval = end - start
            if interval > 1e-12:
                hits, events = self._advance_interval(start, interval)
                hit_events.extend(hits)
                world_events.extend(events)
        world_events.extend(self._spawn_due(t_end))
        world_events.sort(key=lambda event: event.time)
        hit_events.sort(key=lambda event: event.time)

        self.t = t_end
        self.timeline.extend(world_events)
        self.events.extend(hit_events)
        return hit_events

    def _spawn_due(self, t: float) -> list[WorldEvent]:
        events: list[WorldEvent] = []
        for target_id, body in self.threats.items():
            if not body.active and not body.dead and body.model.launch_time <= t + 1e-9:
                body.spawn()
                events.append(
                    WorldEvent(
                        kind=EventKind.THREAT_LAUNCH,
                        time=t,
                        body_id=target_id,
                        point=body.pos.copy(),
                    )
                )
        return events

    def _advance_interval(self, t0: float, dt: float) -> tuple[list[HitEvent], list[WorldEvent]]:
        threat_moves: dict[int, Motion] = {}
        world_events: list[WorldEvent] = []
        for tid, body in self.threats.items():
            if not body.active:
                continue
            motion = body.step(t0, dt)
            threat_moves[tid] = motion
            if motion.done:
                kind = (
                    EventKind.THREAT_IMPACT
                    if abs(body.pos[2]) <= 1e-6
                    else EventKind.THREAT_EXPIRED
                )
                world_events.append(
                    WorldEvent(
                        kind=kind,
                        time=body.history_t[-1],
                        body_id=tid,
                        point=body.pos.copy(),
                    )
                )

        interceptor_moves: dict[int, Motion] = {}
        for sid, body in self.interceptors.items():
            if body.active:
                interceptor_moves[sid] = body.step(t0, dt)

        hit_events: list[HitEvent] = []
        killed_targets: set[int] = set()
        for sid, ic_motion in interceptor_moves.items():
            interceptor = self.interceptors[sid]
            assert interceptor.target_id is not None
            hit_tid: int | None = None
            hit_u = 0.0
            hit_dist = math.inf
            hit_duration = ic_motion.elapsed
            best_interceptor_end = ic_motion.p1

            if ic_motion.elapsed <= 1e-12:
                if not ic_motion.done:
                    continue
            else:
                for tid, threat_motion in threat_moves.items():
                    if tid in killed_targets or threat_motion.elapsed <= 1e-12:
                        continue
                    common_duration = min(ic_motion.elapsed, threat_motion.elapsed)
                    if common_duration <= 1e-12:
                        continue
                    p_end = ic_motion.p0 + (common_duration / ic_motion.elapsed) * (
                        ic_motion.p1 - ic_motion.p0
                    )
                    q_end = threat_motion.p0 + (common_duration / threat_motion.elapsed) * (
                        threat_motion.p1 - threat_motion.p0
                    )
                    u, dist = closest_approach(ic_motion.p0, p_end, threat_motion.p0, q_end)
                    if tid == interceptor.target_id:
                        interceptor.min_distance = min(interceptor.min_distance, dist)
                    if dist <= self.kill_radius and dist < hit_dist:
                        hit_tid = tid
                        hit_u = u
                        hit_dist = dist
                        hit_duration = common_duration
                        best_interceptor_end = p_end

            if hit_tid is not None:
                hit_time = t0 + hit_u * hit_duration
                hit_point = ic_motion.p0 + hit_u * (best_interceptor_end - ic_motion.p0)
                interceptor.active = False
                interceptor.dead = True
                interceptor.history_t[-1] = hit_time
                interceptor.history_s[-1][:3] = hit_point
                target = self.threats[hit_tid]
                target.active = False
                target.dead = True
                target.history_t[-1] = hit_time
                target.history_s[-1][:3] = hit_point
                killed_targets.add(hit_tid)
                legacy = HitEvent(
                    shot_id=sid,
                    target_id=hit_tid,
                    time=hit_time,
                    hit=True,
                    point=hit_point,
                    min_distance=hit_dist,
                )
                hit_events.append(legacy)
                world_events.append(
                    WorldEvent(
                        kind=EventKind.HIT,
                        time=hit_time,
                        body_id=sid,
                        target_id=hit_tid,
                        point=hit_point.copy(),
                        min_distance=hit_dist,
                    )
                )
            elif ic_motion.done:
                miss_time = interceptor.history_t[-1]
                miss_point = interceptor.pos.copy()
                legacy = HitEvent(
                    shot_id=sid,
                    target_id=interceptor.target_id,
                    time=miss_time,
                    hit=False,
                    point=miss_point,
                    min_distance=interceptor.min_distance,
                )
                hit_events.append(legacy)
                world_events.append(
                    WorldEvent(
                        kind=EventKind.MISS,
                        time=miss_time,
                        body_id=sid,
                        target_id=interceptor.target_id,
                        point=miss_point.copy(),
                        min_distance=interceptor.min_distance,
                    )
                )

        # A target killed during this interval never reaches its ground/expiry
        # event, even though integration initially advanced it that far.
        world_events = [
            event
            for event in world_events
            if event.kind not in (EventKind.THREAT_IMPACT, EventKind.THREAT_EXPIRED)
            or event.body_id not in killed_targets
        ]
        return hit_events, world_events
