from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from strawdome.classification.classifier import classify
from strawdome.dzialko import (
    Dzialko,
    KomendaStrzalu,
    KonfiguracjaPlanisty,
    PlanistaObrony,
    SterownikDzialka,
)
from strawdome.prediction.ekf import EkfConfig, EkfEstimate, motion_for_kind, track_ekf
from strawdome.prediction.predictor import Prediction, predict
from strawdome.radar import Measurement, RadarConfig, RadarScan, scan_scenario
from strawdome.runtime import scan_snapshot
from strawdome.scenario import Scenario, ScenarioSetup
from strawdome.world import HitEvent, InterceptorConfig, World, WorldSnapshot

MUZZLE_SPEED = 900.0  # [m/s]

DEFAULT_RADAR = RadarConfig(
    scan_period=0.5,
    position_std=20.0,
    max_range=45_000.0,
    detection_probability=0.95,
    edge_detection_probability=0.75,
)

DEFAULT_ZONE_VALUES = {"city": 10.0, "town_north": 5.0, "airbase": 12.0}
DEFAULT_CLASS_WEIGHTS = {
    "mortar": 1.0,
    "rocket_short": 2.0,
    "rocket_long": 3.0,
    "drone": 1.5,
    "cruise_missile": 4.0,
}


@dataclass(frozen=True)
class Track:
    target_id: int
    measurements: list[Measurement]
    kind: str
    probabilities: dict[str, float]
    estimates: list[EkfEstimate]
    predictions: list[Prediction]


def group_detections(
    scenario: Scenario, rng: np.random.Generator, radar_config: RadarConfig
) -> dict[int, list[Measurement]]:
    measurements_by_id: dict[int, list[Measurement]] = defaultdict(list)
    for scan in scan_scenario(scenario, rng, radar_config):
        for detection in scan.detections:
            measurements_by_id[detection.target_id].append(detection.measurement)
    return dict(measurements_by_id)


def classify_track(
    model: RandomForestClassifier, measurements: list[Measurement], window: float
) -> dict[str, float]:
    t0 = measurements[0].t
    selected = [m for m in measurements if m.t - t0 <= window]
    if len(selected) < 3:
        selected = measurements[:3]
    return classify(model, selected)


def _ekf_config(kind: str, scenario: Scenario, radar_config: RadarConfig) -> EkfConfig:
    return EkfConfig(
        motion=motion_for_kind(kind),
        position_std=radar_config.position_std,
        wind=tuple(float(w) for w in scenario.wind),
    )


def track_scenario(
    scenario: Scenario,
    model: RandomForestClassifier,
    rng: np.random.Generator,
    radar_config: RadarConfig | None = None,
    classify_window: float = 10.0,
) -> dict[int, Track]:
    radar_config = radar_config or RadarConfig()
    tracks = {}
    for target_id, measurements in group_detections(scenario, rng, radar_config).items():
        if len(measurements) < 3:
            continue
        probabilities = classify_track(model, measurements, classify_window)
        kind = max(probabilities, key=probabilities.get)
        estimates = list(track_ekf(measurements, _ekf_config(kind, scenario, radar_config)))
        predictions = [
            predict(e, scenario.config.zones, history=estimates[: i + 1])
            for i, e in enumerate(estimates)
        ]
        tracks[target_id] = Track(
            target_id, measurements, kind, probabilities, estimates, predictions
        )
    return tracks


@dataclass(frozen=True)
class SimulationResult:
    scenario: Scenario
    world: World
    commands: tuple[KomendaStrzalu, ...]
    events: tuple[HitEvent, ...]

    @property
    def intercepted_ids(self) -> set[int]:
        return {e.target_id for e in self.events if e.hit}


@dataclass
class _LiveTrack:
    measurements: list[Measurement] = field(default_factory=list)


def _live_tracks(
    scenario: Scenario,
    model: RandomForestClassifier,
    live: dict[int, _LiveTrack],
    world: World,
    radar_config: RadarConfig,
    skip: set[int],
    classify_window: float,
) -> dict[int, Track]:
    tracks: dict[int, Track] = {}
    for target_id, lt in live.items():
        if target_id in skip or world.threats[target_id].dead or len(lt.measurements) < 3:
            continue
        probabilities = classify_track(model, lt.measurements, classify_window)
        kind = max(probabilities, key=probabilities.get)
        estimates = list(track_ekf(lt.measurements, _ekf_config(kind, scenario, radar_config)))
        if not estimates:
            continue
        prediction = predict(estimates[-1], scenario.config.zones, history=estimates)
        tracks[target_id] = Track(
            target_id=target_id,
            measurements=lt.measurements,
            kind=kind,
            probabilities=probabilities,
            estimates=[estimates[-1]],
            predictions=[prediction],
        )
    return tracks


class DefenseLoop:
    def __init__(
        self,
        setup: Scenario | ScenarioSetup,
        classifier: RandomForestClassifier,
        *,
        radar_rng: np.random.Generator | None = None,
        radar_config: RadarConfig | None = None,
        interceptor_config: InterceptorConfig | None = None,
        predict_period: float = 1.0,
        classify_window: float = 10.0,
        on_scan: Callable[[RadarScan], None] | None = None,
    ) -> None:
        # DO NOT HOIST THIS IMPORT to module level: pipeline_adapter imports Track
        # from this module
        from strawdome.pipeline_adapter import KonfiguracjaAdapteraPredykcji

        self.setup = setup
        self.classifier = classifier
        self.radar_rng = radar_rng or np.random.default_rng(0)
        self.radar_config = radar_config or DEFAULT_RADAR
        self.interceptor_config = interceptor_config or InterceptorConfig()
        self.predict_period = predict_period
        self.classify_window = classify_window
        self.on_scan = on_scan

        gun = Dzialko(
            pojemnosc_magazynka=4,
            predkosc_azymutu=45.0,
            predkosc_kata_lufy=30.0,
            odstep_miedzy_strzalami=1.5,
            czas_przeladowania=5.0,
        )
        self.controller = SterownikDzialka(
            gun,
            planista=PlanistaObrony(
                gun,
                KonfiguracjaPlanisty(
                    predkosc_pocisku=MUZZLE_SPEED,
                    czas_lotu_max=self.interceptor_config.t_max,
                    wagi_klas=dict(DEFAULT_CLASS_WEIGHTS),
                ),
            ),
        )
        self.adapter_config = KonfiguracjaAdapteraPredykcji(
            wartosci_stref=dict(DEFAULT_ZONE_VALUES)
        )

        self.commands: list[KomendaStrzalu] = []
        self.detections = 0
        self._live: dict[int, _LiveTrack] = {}
        self._engaged: set[int] = set()
        self._removed: set[int] = set()
        self._next_scan = 0.0
        self._next_predict = 0.0

    def __call__(self, world: World, snapshot: WorldSnapshot) -> None:
        from strawdome.pipeline_adapter import przygotuj_pakiet_prognoz

        if world.t + 1e-9 < self._next_scan:
            return
        scan = scan_snapshot(snapshot, self.radar_config, self.radar_rng)
        self.detections += len(scan.detections)
        if self.on_scan is not None:
            self.on_scan(scan)
        for detection in scan.detections:
            self._live.setdefault(detection.target_id, _LiveTrack()).measurements.append(
                detection.measurement
            )
        self._next_scan += self.radar_config.scan_period

        if world.t + 1e-9 >= self._next_predict:
            tracks = _live_tracks(
                self.setup,
                self.classifier,
                self._live,
                world,
                self.radar_config,
                self._engaged,
                self.classify_window,
            )
            packet = przygotuj_pakiet_prognoz(self.setup, tracks, konfiguracja=self.adapter_config)
            if packet.prognozy:
                self.controller.opublikuj_prognozy(world.t, packet.prognozy)
            self._next_predict += self.predict_period

        # objects that are down are no longer targets
        for target_id, body in world.threats.items():
            if body.dead and target_id not in self._removed:
                self._removed.add(target_id)
                self.controller.usun_prognoze(world.t, target_id)

        self.fire(world)

    def fire(self, world: World) -> None:
        for cmd in self.controller.krok_do(world.t):
            self.commands.append(cmd)
            self._engaged.add(cmd.cel_id)
            body = world.spawn_interceptor(
                shot_id=cmd.strzal_id,
                target_id=cmd.cel_id,
                launch_point=np.asarray(cmd.pozycja_wylotowa, dtype=float),
                velocity=np.asarray(cmd.predkosc_poczatkowa, dtype=float),
                launch_time=cmd.czas,
                config=self.interceptor_config,
            )
            gap = world.t - cmd.czas
            if gap > 1e-9:
                body.step(cmd.czas, gap)


def run_simulation(
    scenario: Scenario,
    classifier: RandomForestClassifier,
    *,
    radar_rng: np.random.Generator | None = None,
    radar_config: RadarConfig | None = None,
    interceptor_config: InterceptorConfig | None = None,
    dt: float = 0.05,
    t_max: float = 600.0,
    predict_period: float = 1.0,
    classify_window: float = 10.0,
) -> SimulationResult:
    defense = DefenseLoop(
        scenario,
        classifier,
        radar_rng=radar_rng,
        radar_config=radar_config,
        interceptor_config=interceptor_config,
        predict_period=predict_period,
        classify_window=classify_window,
    )
    world = World(wind=scenario.wind, kill_radius=defense.interceptor_config.kill_radius)
    for rec in scenario.threats:
        world.add_threat(rec.target_id, rec.threat)

    while world.has_active() and world.t < t_max:
        defense(world, world.snapshot())
        world.step(dt)

    defense.fire(world)
    return SimulationResult(
        scenario=scenario,
        world=world,
        commands=tuple(defense.commands),
        events=tuple(world.events),
    )
