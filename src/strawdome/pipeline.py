from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from strawdome.dzialko import (
    Dzialko,
    KomendaStrzalu,
    KonfiguracjaIntegracji,
    KonfiguracjaPlanisty,
    PlanistaObrony,
    StatusWynikuStrzalu,
    SterownikObrony,
    WynikStrzalu,
)
from strawdome.dzialko.integracja import ModelKlasyfikacji
from strawdome.radar import Measurement, RadarConfig, RadarDetection, RadarScan
from strawdome.scenario import Scenario
from strawdome.world import HitEvent, InterceptorConfig, World


@dataclass(frozen=True)
class SimulationResult:
    scenario: Scenario
    world: World
    commands: tuple[KomendaStrzalu, ...]
    events: tuple[HitEvent, ...]

    @property
    def intercepted_ids(self) -> set[int]:
        return {e.target_id for e in self.events if e.hit}


def _scan_world(world: World, radar_config: RadarConfig, rng: np.random.Generator) -> RadarScan:
    detections: list[RadarDetection] = []
    for target_id, pos in world.active_threats().items():
        _, p_det = radar_config.coverage(pos)
        if p_det > 0.0 and rng.random() < p_det:
            noisy = pos + rng.normal(0.0, radar_config.position_std, size=3)
            detections.append(RadarDetection(target_id, Measurement(world.t, noisy)))
    return RadarScan(world.t, tuple(detections))


def run_simulation(
    scenario: Scenario,
    classifier: ModelKlasyfikacji,
    *,
    radar_rng: np.random.Generator | None = None,
    radar_config: RadarConfig | None = None,
    interceptor_config: InterceptorConfig | None = None,
    dt: float = 0.05,
    t_max: float = 600.0,
) -> SimulationResult:
    radar_rng = radar_rng or np.random.default_rng(0)
    radar_config = radar_config or RadarConfig(
        scan_period=0.5,
        position_std=20.0,
        max_range=45_000.0,
        detection_probability=0.95,
        edge_detection_probability=0.75,
    )
    ic_cfg = interceptor_config or InterceptorConfig()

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
    planner = PlanistaObrony(
        gun,
        KonfiguracjaPlanisty(
            predkosc_pocisku=900.0,
            czas_lotu_max=ic_cfg.t_max,
            wagi_klas={
                "mortar": 1.0,
                "rocket_short": 2.0,
                "rocket_long": 3.0,
                "drone": 1.5,
                "cruise_missile": 4.0,
            },
        ),
    )
    controller = SterownikObrony(
        classifier,
        scenario.config.zones,
        planner,
        radar_config=radar_config,
        wiatr=tuple(float(x) for x in scenario.wind),
        konfiguracja=KonfiguracjaIntegracji(
            wartosci_stref={"city": 10.0, "town_north": 5.0, "airbase": 12.0},
            timeout_sledzenia=3.0,
        ),
    )

    commands: list[KomendaStrzalu] = []

    def handle_commands(new_cmds: tuple[KomendaStrzalu, ...]) -> None:
        for cmd in new_cmds:
            commands.append(cmd)
            world.spawn_interceptor(
                shot_id=cmd.strzal_id,
                target_id=cmd.cel_id,
                launch_point=np.asarray(cmd.pozycja_wylotowa, dtype=float),
                velocity=np.asarray(cmd.predkosc_poczatkowa, dtype=float),
                launch_time=cmd.czas,
                config=ic_cfg,
            )

    next_scan = 0.0
    while world.has_active() and world.t < t_max:
        if world.t + 1e-9 >= next_scan:
            scan = _scan_world(world, radar_config, radar_rng)
            update = controller.przetworz_skan(scan)
            handle_commands(update.nowe_komendy)
            next_scan += radar_config.scan_period

        for event in world.step(dt):
            t_ev = max(event.time, controller.czas)
            handle_commands(controller.krok_do(t_ev))
            controller.zglos_wynik(
                WynikStrzalu(
                    strzal_id=event.shot_id,
                    cel_id=event.target_id,
                    czas=t_ev,
                    status=(
                        StatusWynikuStrzalu.TRAFIENIE
                        if event.hit
                        else StatusWynikuStrzalu.CHYBIENIE
                    ),
                    punkt=(
                        float(event.point[0]),
                        float(event.point[1]),
                        float(event.point[2]),
                    ),
                )
            )

    return SimulationResult(
        scenario=scenario,
        world=world,
        commands=tuple(commands),
        events=tuple(world.events),
    )
