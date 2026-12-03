from __future__ import annotations

from collections import defaultdict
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
from strawdome.radar import Measurement, RadarConfig, RadarDetection, RadarScan, scan_scenario
from strawdome.scenario import Scenario
from strawdome.world import HitEvent, InterceptorConfig, World

DEFAULT_INTERCEPTOR = InterceptorConfig(
    mass=20.0, diameter=0.08, cd=0.0, t_max=15.0, kill_radius=40.0
)

DEFAULT_RADAR = RadarConfig(
    scan_period=0.25,
    position_std=8.0,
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


def _scan_world(world: World, radar_config: RadarConfig, rng: np.random.Generator) -> RadarScan:
    detections: list[RadarDetection] = []
    for target_id, pos in world.active_threats().items():
        _, p_det = radar_config.coverage(pos)
        if p_det > 0.0 and rng.random() < p_det:
            noisy = pos + rng.normal(0.0, radar_config.position_std, size=3)
            detections.append(RadarDetection(target_id, Measurement(world.t, noisy)))
    return RadarScan(world.t, tuple(detections))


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
    # DO NOT HOIST THIS IMPORT to module level: pipeline_adapter imports Track from
    # this module, so a top-level import here is a circular import and every entry
    # point dies on startup.
    from strawdome.pipeline_adapter import (
        KonfiguracjaAdapteraPredykcji,
        przygotuj_pakiet_prognoz,
    )

    radar_rng = radar_rng or np.random.default_rng(0)
    radar_config = radar_config or DEFAULT_RADAR
    ic_cfg = interceptor_config or DEFAULT_INTERCEPTOR

    world = World(wind=scenario.wind, kill_radius=ic_cfg.kill_radius)
    for rec in scenario.threats:
        world.add_threat(rec.target_id, rec.threat)

    gun = Dzialko(
        pojemnosc_magazynka=4,
        predkosc_azymutu=45.0,
        predkosc_kata_lufy=30.0,
        odstep_miedzy_strzalami=1.5,
        czas_przeladowania=5.0,
    )
    controller = SterownikDzialka(
        gun,
        planista=PlanistaObrony(
            gun,
            KonfiguracjaPlanisty(
                predkosc_pocisku=900.0,
                czas_lotu_max=ic_cfg.t_max,
                wagi_klas=dict(DEFAULT_CLASS_WEIGHTS),
            ),
        ),
    )
    adapter_config = KonfiguracjaAdapteraPredykcji(wartosci_stref=dict(DEFAULT_ZONE_VALUES))

    live: dict[int, _LiveTrack] = {}
    commands: list[KomendaStrzalu] = []
    engaged: set[int] = set()
    removed: set[int] = set()

    def handle_commands(new_cmds: tuple[KomendaStrzalu, ...]) -> None:
        for cmd in new_cmds:
            commands.append(cmd)
            engaged.add(cmd.cel_id)
            body = world.spawn_interceptor(
                shot_id=cmd.strzal_id,
                target_id=cmd.cel_id,
                launch_point=np.asarray(cmd.pozycja_wylotowa, dtype=float),
                velocity=np.asarray(cmd.predkosc_poczatkowa, dtype=float),
                launch_time=cmd.czas,
                config=ic_cfg,
            )
            gap = world.t - cmd.czas
            if gap > 1e-9:
                body.step(cmd.czas, gap)

    next_scan = 0.0
    next_predict = 0.0
    while world.has_active() and world.t < t_max:
        if world.t + 1e-9 >= next_scan:
            scan = _scan_world(world, radar_config, radar_rng)
            for detection in scan.detections:
                live.setdefault(detection.target_id, _LiveTrack()).measurements.append(
                    detection.measurement
                )
            next_scan += radar_config.scan_period

            if world.t + 1e-9 >= next_predict:
                tracks = _live_tracks(
                    scenario, classifier, live, world, radar_config, engaged, classify_window
                )
                packet = przygotuj_pakiet_prognoz(scenario, tracks, konfiguracja=adapter_config)
                if packet.prognozy:
                    controller.opublikuj_prognozy(world.t, packet.prognozy)
                next_predict += predict_period

            # objects that are down are no longer targets
            for target_id, body in world.threats.items():
                if body.dead and target_id not in removed:
                    removed.add(target_id)
                    controller.usun_prognoze(world.t, target_id)

            handle_commands(controller.krok_do(world.t))

        world.step(dt)

    handle_commands(controller.krok_do(world.t))
    return SimulationResult(
        scenario=scenario,
        world=world,
        commands=tuple(commands),
        events=tuple(world.events),
    )
