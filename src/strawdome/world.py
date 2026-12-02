from __future__ import annotations

import math
from dataclasses import dataclass, field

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

    def step(self, world_t: float, dt: float) -> tuple[Vec, Vec, bool]:
        """Returns ``(prev_pos, new_pos, done)``."""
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
        return prev_s[:3], new_s[:3], done


class World:
    def __init__(self, *, wind: Vec | None = None, kill_radius: float = 30.0) -> None:
        self.t: float = 0.0
        self.wind: Vec = np.zeros(3) if wind is None else np.asarray(wind, dtype=float)
        self.kill_radius = kill_radius
        self.threats: dict[int, Body] = {}
        self.interceptors: dict[int, Body] = {}
        self.events: list[HitEvent] = []

    def add_threat(self, target_id: int, threat: Threat) -> None:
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
        return body

    def active_threats(self) -> dict[int, Vec]:
        return {tid: b.pos.copy() for tid, b in self.threats.items() if b.active}

    def has_active(self) -> bool:
        return any(not b.dead for b in self.threats.values()) or any(
            not b.dead for b in self.interceptors.values()
        )

    def step(self, dt: float) -> list[HitEvent]:
        # 1. Spawn threats scheduled to launch by now
        for body in self.threats.values():
            if not body.active and not body.dead and body.model.launch_time <= self.t + 1e-9:
                body.spawn()

        # 2. Integrate all active threats and interceptors
        threat_moves: dict[int, tuple[Vec, Vec]] = {}
        for tid, body in self.threats.items():
            if body.active:
                p0, p1, _ = body.step(self.t, dt)
                threat_moves[tid] = (p0, p1)

        interceptor_moves: dict[int, tuple[Vec, Vec, bool]] = {}
        for sid, body in self.interceptors.items():
            if body.active:
                interceptor_moves[sid] = body.step(self.t, dt)

        # 3. Continuous closest-approach hit detection over the step
        new_events: list[HitEvent] = []
        for sid, (p0, p1, ended) in interceptor_moves.items():
            ic = self.interceptors[sid]
            assert ic.target_id is not None
            hit_tid: int | None = None
            hit_u = 1.0
            hit_dist = math.inf

            for tid, (q0, q1) in threat_moves.items():
                if self.threats[tid].dead:
                    continue
                u, dist = closest_approach(p0, p1, q0, q1)
                if tid == ic.target_id:
                    ic.min_distance = min(ic.min_distance, dist)
                if dist <= self.kill_radius and dist < hit_dist:
                    hit_tid, hit_u, hit_dist = tid, u, dist

            if hit_tid is not None:
                hit_time = self.t + hit_u * dt
                hit_point = p0 + hit_u * (p1 - p0)
                ic.active = False
                ic.dead = True
                ic.history_t[-1] = hit_time
                ic.history_s[-1][:3] = hit_point
                target = self.threats[hit_tid]
                target.active = False
                target.dead = True
                target.history_t[-1] = hit_time
                target.history_s[-1][:3] = hit_point
                event = HitEvent(
                    shot_id=sid,
                    target_id=hit_tid,
                    time=hit_time,
                    hit=True,
                    point=hit_point,
                    min_distance=hit_dist,
                )
                self.events.append(event)
                new_events.append(event)
            elif ended:
                event = HitEvent(
                    shot_id=sid,
                    target_id=ic.target_id,
                    time=ic.history_t[-1],
                    hit=False,
                    point=ic.pos.copy(),
                    min_distance=ic.min_distance,
                )
                self.events.append(event)
                new_events.append(event)

        self.t += dt
        return new_events
