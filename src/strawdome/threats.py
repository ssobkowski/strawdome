from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import ClassVar

import numpy as np

from strawdome.physics import (
    GRAVITY,
    SPEED_OF_SOUND,
    G,
    Phase,
    Trajectory,
    Vec,
    air_density,
    drag_acceleration,
    simulate_phases,
    thrust_acceleration,
)


def direction(heading: float, elevation: float) -> Vec:
    """Wektor jednostkowy dla kursu (0 = północ, zgodnie z zegarem) i kąta nad horyzontem."""
    ce = math.cos(elevation)
    return np.array([ce * math.sin(heading), ce * math.cos(heading), math.sin(elevation)])


def bearing(src: Vec, dst: Vec) -> float:
    """Kurs z ``src`` do ``dst`` (0 = północ, pi/2 = wschód)."""
    return math.atan2(dst[0] - src[0], dst[1] - src[1])


@dataclass(frozen=True, kw_only=True, eq=False)
class Threat(ABC):
    kind: str
    launch_point: Vec
    launch_time: float = 0.0  # [s], czas scenariusza
    dt: float = 0.05  # krok całkowania [s]
    t_max: float = 3_600.0  # limit czasu lotu [s]

    @abstractmethod
    def initial_state(self) -> Vec: ...

    @abstractmethod
    def phases(self) -> list[Phase]:
        """Fazy lotu. Ostatnia musi kończyć się na `t_max`."""

    def fly(self, dt: float | None = None) -> Trajectory:
        return simulate_phases(
            self.phases(),
            self.initial_state(),
            t0=self.launch_time,
            dt=self.dt if dt is None else dt,
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class Ballistic(Threat):
    """Niekierowany pocisk."""

    heading: float  # [rad], 0 = północ
    elevation: float  # [rad] nad horyzontem
    launch_speed: float  # prędkość wylotowa / zejścia z wyrzutni [m/s]
    mass: float  # masa bez paliwa [kg]
    diameter: float  # [m]
    cd: float
    wind: Vec = field(default_factory=lambda: np.zeros(3))
    MACH_TABLE: ClassVar[tuple[float, ...]]
    CD_TABLE: ClassVar[tuple[float, ...]]

    @property
    def area(self) -> float:
        return math.pi * self.diameter**2 / 4

    @abstractmethod
    def mass_at(self, t: float) -> float: ...

    def initial_state(self) -> Vec:
        v0 = self.launch_speed * direction(self.heading, self.elevation)
        return np.concatenate((self.launch_point, v0))

    def cd_at(self, vel: Vec) -> float:
        """
        Współczynnik oporu aerodynamicznego dla obecnej prędkości

        Applied Ballistics for Long Range Shooting, 3rd ed., Eq. 2.2 (form factor),
        z krzywą wzorcową z tabeli klasy zamiast G7:
            i = cd / CD_TABLE[0]
            cd(M) = i * CD_TABLE(M)
        """
        mach = float(np.linalg.norm(vel)) / SPEED_OF_SOUND
        form_factor = self.cd / self.CD_TABLE[0]
        return form_factor * float(np.interp(mach, self.MACH_TABLE, self.CD_TABLE))

    def coast_acceleration(self, t: float, s: Vec) -> Vec:
        """a = g + a_op"""
        m = self.mass_at(t)
        v_rel = s[3:] - self.wind
        return GRAVITY + drag_acceleration(
            v_rel, air_density(s[2]), self.cd_at(v_rel), self.area, m
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class Mortar(Ballistic):
    # Magier & Merda, PTU 140(4)/2016, Tabela 1 (pomiar, 120 mm)
    MACH_TABLE: ClassVar[tuple[float, ...]] = (0.7, 0.8, 0.9, 0.95, 1, 1.05, 1.1, 1.2)
    CD_TABLE: ClassVar[tuple[float, ...]] = (
        0.1145,
        0.1206,
        0.1405,
        0.2236,
        0.4357,
        0.4723,
        0.4941,
        0.5176,
    )

    def mass_at(self, t: float) -> float:
        return self.mass

    def phases(self) -> list[Phase]:
        return [Phase(self.t_max, self.coast_acceleration)]


@dataclass(frozen=True, kw_only=True, eq=False)
class Rocket(Ballistic):
    # Aerodynamic Coefficients Prediction for 122 mm Rocket by Using Computational Fluid Dynamics
    MACH_TABLE: ClassVar[tuple[float, ...]] = (
        0.2,
        0.4,
        0.6,
        0.8,
        1.0,
        1.1,
        1.2,
        1.4,
        1.6,
        1.8,
        2.0,
        2.2,
    )
    CD_TABLE: ClassVar[tuple[float, ...]] = (
        0.46,
        0.48,
        0.50,
        0.54,
        0.60,
        0.61,
        0.61,
        0.57,
        0.54,
        0.51,
        0.47,
        0.42,
    )

    propellant_mass: float  # [kg]
    thrust: float  # [N]
    burn_time: float  # [s]

    def mass_at(self, t: float) -> float:
        """Paliwo spala się liniowo przez `burn_time`, potem masa jest stała."""
        return self.mass + self.propellant_mass * max(0.0, 1 - t / self.burn_time)

    def boost_acceleration(self, t: float, s: Vec) -> Vec:
        """a = g + a_op + a_ciąg"""
        v_rel = s[3:] - self.wind
        return self.coast_acceleration(t, s) + thrust_acceleration(
            v_rel, self.thrust, self.mass_at(t)
        )

    def phases(self) -> list[Phase]:
        return [
            Phase(self.burn_time, self.boost_acceleration),
            Phase(self.t_max, self.coast_acceleration),
        ]


@dataclass(frozen=True, kw_only=True, eq=False)
class Cruise(Threat):
    """
    Pocisk kierowany: wznosi się na wysokość przelotową, kluczy do celu, nurkuje.

    Model kinematyczny zamiast sił: prędkość dąży do zadanej z opóźnieniem response_time
    i ograniczonym przyspieszeniem.
    """

    aim_point: Vec
    cruise_speed: float  # [m/s]
    cruise_altitude: float  # [m]
    dive_distance: float  # odległość pozioma od celu, od której nurkuje [m]
    dive_speed: float  # [m/s]
    weave_amplitude: float = 0.0  # [rad]
    weave_period: float = 30.0  # [s]
    weave_phase: float = 0.0  # [rad]
    max_accel: float = 0.5 * G  # [m/s^2]
    response_time: float = 2.0  # [s]
    dt: float = 0.1
    wind: Vec

    def initial_state(self) -> Vec:
        hdg = bearing(self.launch_point, self.aim_point)
        v0 = self.cruise_speed * direction(hdg, math.radians(15))
        return np.concatenate((self.launch_point, v0 + self.wind))

    def commanded_velocity(self, t: float, pos: Vec) -> Vec:
        to_aim = self.aim_point - pos
        if math.hypot(to_aim[0], to_aim[1]) < self.dive_distance:
            return self.dive_speed * to_aim / np.linalg.norm(to_aim)
        weave = self.weave_amplitude * math.sin(
            2 * math.pi * t / self.weave_period + self.weave_phase
        )
        hdg = bearing(pos, self.aim_point) + weave
        climb_limit = 0.3 * self.cruise_speed
        vz = float(np.clip((self.cruise_altitude - pos[2]) / 5.0, -climb_limit, climb_limit))
        return np.array([self.cruise_speed * math.sin(hdg), self.cruise_speed * math.cos(hdg), vz])

    def acceleration(self, t: float, s: Vec) -> Vec:
        v_rel = s[3:] - self.wind
        a = (self.commanded_velocity(t, s[:3]) - v_rel) / self.response_time
        norm = float(np.linalg.norm(a))
        if norm > self.max_accel:
            a = a * (self.max_accel / norm)
        return a

    def phases(self) -> list[Phase]:
        return [Phase(self.t_max, self.acceleration)]


@dataclass(frozen=True)
class Preset:
    """Przedziały, z których losowane są parametry. Krotki (lo, hi) losowane jednostajnie."""

    family: type[Threat]
    launch_distance: tuple[float, float]  # odległość pozioma start -> cel [m]
    params: dict[str, tuple[float, float]]

    # Tylko Ballistic
    elevation_deg: tuple[float, float] = (0.0, 0.0)
    heading_error_deg: float = 0.0
    elevation_error_deg: float = 0.0


PRESETS: dict[str, Preset] = {
    "mortar": Preset(
        family=Mortar,
        launch_distance=(1_000.0, 4_000.0),
        params={
            "launch_speed": (250.0, 320.0),
            "mass": (12.0, 14.0),
            "diameter": (0.12, 0.12),
            "cd": (0.28, 0.35),
        },
        elevation_deg=(45.0, 85.0),  # ogień stromotorowy
        heading_error_deg=0.5,
        elevation_error_deg=0.5,
    ),
    "rocket_short": Preset(
        family=Rocket,
        launch_distance=(3_000.0, 9_000.0),
        params={
            "launch_speed": (20.0, 30.0),
            "mass": (18.0, 22.0),
            "propellant_mass": (8.0, 12.0),
            "thrust": (7_000.0, 8_000.0),
            "burn_time": (1.5, 1.8),
            "diameter": (0.115, 0.115),
            "cd": (0.35, 0.5),
        },
        elevation_deg=(10.0, 45.0),
        heading_error_deg=2.0,
        elevation_error_deg=1.0,
    ),
    "rocket_long": Preset(
        family=Rocket,
        launch_distance=(10_000.0, 24_000.0),
        params={
            "launch_speed": (30.0, 40.0),
            "mass": (40.0, 45.0),
            "propellant_mass": (20.0, 22.0),
            "thrust": (19_000.0, 22_000.0),
            "burn_time": (1.8, 2.0),
            "diameter": (0.122, 0.122),
            "cd": (0.3, 0.4),
        },
        elevation_deg=(10.0, 45.0),
        heading_error_deg=1.0,
        elevation_error_deg=0.5,
    ),
    "drone": Preset(
        family=Cruise,
        launch_distance=(20_000.0, 60_000.0),
        params={
            "cruise_speed": (40.0, 55.0),
            "cruise_altitude": (300.0, 1_500.0),
            "dive_distance": (800.0, 2_000.0),
            "dive_speed": (60.0, 80.0),
            "weave_amplitude": (0.0, math.radians(25)),
            "weave_period": (20.0, 60.0),
            "max_accel": (0.3 * G, 0.6 * G),
        },
    ),
    "cruise_missile": Preset(
        family=Cruise,
        launch_distance=(30_000.0, 65_000.0),
        params={
            "cruise_speed": (220.0, 260.0),
            "cruise_altitude": (60.0, 200.0),
            "dive_distance": (1_000.0, 2_500.0),
            "dive_speed": (250.0, 280.0),
            "weave_amplitude": (0.0, math.radians(8)),
            "weave_period": (20.0, 40.0),
            "max_accel": (2 * G, 4 * G),
            "response_time": (1.0, 2.0),
        },
    ),
}


def horizontal_range(threat: Ballistic) -> float:
    """Zasięg liczony tym samym krokiem, którym pocisk potem leci."""
    d = threat.fly().impact_point - threat.launch_point
    return math.hypot(d[0], d[1])


def solve_elevation(threat: Ballistic, target_range: float, lo: float, hi: float) -> float:
    """Bisekcja kąta w [lo, hi] (radiany), żeby ``threat`` doleciał na ``target_range``.

    Zakłada, że zasięg jest monotoniczny w przedziale. Gdy cel jest poza zasięgiem, zwraca
    bliższy koniec przedziału, więc pocisk spada przed albo za celem.
    """

    def err(el: float) -> float:
        return horizontal_range(replace(threat, elevation=el)) - target_range

    e_lo, e_hi = err(lo), err(hi)
    if e_lo * e_hi > 0:
        return lo if abs(e_lo) < abs(e_hi) else hi
    for _ in range(20):
        mid = (lo + hi) / 2
        e_mid = err(mid)
        if abs(e_mid) < 10.0:
            return mid
        if e_mid * e_lo > 0:
            lo, e_lo = mid, e_mid
        else:
            hi = mid
    return (lo + hi) / 2


def solve_aim(threat: Ballistic, aim_point: Vec, lo: float, hi: float) -> Ballistic:
    d = aim_point - threat.launch_point
    target_range = math.hypot(d[0], d[1])
    target_bearing = bearing(threat.launch_point, aim_point)
    for _ in range(5):
        el = solve_elevation(threat, target_range, lo, hi)
        threat = replace(threat, elevation=el)
        impact = threat.fly().impact_point
        err = bearing(threat.launch_point, impact) - target_bearing
        err = (err + math.pi) % (2 * math.pi) - math.pi
        threat = replace(threat, heading=threat.heading - err)
    return threat


def make_threat(
    kind: str,
    rng: np.random.Generator,
    *,
    aim_point: Vec,
    launch_time: float = 0.0,
    launch_bearing: float | None = None,
    wind: Vec | None = None,
    aim: bool = True,
) -> Threat:
    """
    Losuje zagrożenie typu ``kind`` wystrzelone z losowego miejsca w stronę ``aim_point``.
    """
    preset = PRESETS[kind]
    params = {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in preset.params.items()}
    dist = float(rng.uniform(*preset.launch_distance))
    if launch_bearing is None:
        launch_bearing = float(rng.uniform(0, 2 * math.pi))
    if wind is None:
        wind = np.zeros(3)
    launch_point = aim_point + dist * direction(launch_bearing, 0.0)
    launch_point[2] = 0.0

    if not issubclass(preset.family, Ballistic):
        return preset.family(
            kind=kind,
            launch_point=launch_point,
            launch_time=launch_time,
            wind=wind,
            aim_point=aim_point,
            weave_phase=float(rng.uniform(0, 2 * math.pi)),
            **params,
        )

    threat = preset.family(
        kind=kind,
        launch_point=launch_point,
        launch_time=launch_time,
        heading=bearing(launch_point, aim_point),
        elevation=0.0,
        wind=wind,
        **params,
    )
    lo, hi = (math.radians(e) for e in preset.elevation_deg)
    if aim:
        threat = solve_aim(threat, aim_point, lo, hi)
    else:
        threat = replace(threat, elevation=float(rng.uniform(lo, hi)))
    return replace(
        threat,
        elevation=threat.elevation + math.radians(rng.normal(0, preset.elevation_error_deg)),
        heading=threat.heading + math.radians(rng.normal(0, preset.heading_error_deg)),
    )
