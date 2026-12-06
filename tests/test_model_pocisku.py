"""Test wymiany solvera balistycznego bez zmiany sterownika."""

from __future__ import annotations

import math

import numpy as np
import pytest

from strawdome.dzialko import (
    Celowanie,
    Dzialko,
    KonfiguracjaMortara,
    ModelMortarPocisku,
    ModelPociskuZSolverem,
    PlanistaObrony,
    PrognozaCelu,
)
from strawdome.physics import Trajectory
from strawdome.world import InterceptorConfig, World


class ModelZWlasnymSolverem:
    typ = "kolegi-pocisk"
    predkosc_wylotowa = 1.0
    czas_lotu_max = 10.0

    def wyznacz_celowanie(self, tor_celu, czas_strzalu, pozycja_dzialka, czas_lotu_max):
        del tor_celu, pozycja_dzialka, czas_lotu_max
        return Celowanie(
            azymut=0.0,
            kat_lufy=45.0,
            czas_spotkania=czas_strzalu + 1.0,
            predkosc_poczatkowa=(11.0, 22.0, 33.0),
        )


class ModelZPrzedwczesnymUpadkiem(ModelMortarPocisku):
    def propaguj(self, czas_strzalu, pozycja, azymut, kat_lufy, czas_lotu, krok_czasu=None):
        del pozycja, azymut, kat_lufy, czas_lotu, krok_czasu
        stan = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        return Trajectory(
            np.array([czas_strzalu, czas_strzalu + 0.01]),
            np.vstack((stan, stan)),
        )


def test_wlasny_solver_modelu_wplywa_na_komende() -> None:
    model: ModelPociskuZSolverem = ModelZWlasnymSolverem()
    stan = np.array([100.0, 0.0, 100.0, 0.0, 0.0, 0.0])
    prognoza = PrognozaCelu(
        cel_id=1,
        klasa="rocket_short",
        tor=Trajectory(np.array([0.0, 20.0]), np.vstack((stan, stan))),
        czas_otrzymania=0.0,
        strefa="city",
    )
    planista = PlanistaObrony(Dzialko(), model_pocisku=model)
    planista.aktualizuj_prognozy([prognoza])
    komenda = planista.krok(3.0)[0]

    assert komenda.typ_pocisku == "kolegi-pocisk"
    assert komenda.predkosc_poczatkowa == (11.0, 22.0, 33.0)
    assert math.isclose(komenda.przewidywany_czas_przechwycenia, komenda.czas + 1.0)


def test_model_mortar_zgodny_z_propagacja_world() -> None:
    config = InterceptorConfig(mass=1.2, diameter=0.04, cd=0.25, t_max=20.0)
    model = ModelMortarPocisku(
        predkosc_wylotowa=180.0,
        konfiguracja=KonfiguracjaMortara(
            masa=config.mass,
            srednica=config.diameter,
            cd=config.cd,
            promien_przechwycenia=config.kill_radius,
            czas_lotu_max=config.t_max,
            wiatr=(4.0, -2.0, 0.0),
        ),
    )
    heading, elevation = math.radians(35.0), math.radians(55.0)
    predicted = model.propaguj(0.0, (0.0, 0.0, 0.0), heading, elevation, 1.0)

    world = World(wind=np.array(model.wiatr), kill_radius=config.kill_radius)
    velocity = model.predkosc_wylotowa * np.array(
        [math.cos(elevation) * math.sin(heading), math.cos(elevation) * math.cos(heading), math.sin(elevation)]
    )
    body = world.spawn_interceptor(
        shot_id=1,
        target_id=7,
        launch_point=np.zeros(3),
        velocity=velocity,
        config=config,
    )
    for _ in range(20):
        world.step(0.05)

    assert body.trajectory.t[-1] == pytest.approx(1.0)
    assert body.trajectory.states[-1, :3] == pytest.approx(predicted.states[-1, :3], abs=1e-8)


def test_model_mortar_uwzglednia_wiatr_i_blad_przechwycenia() -> None:
    target_state = np.array([100.0, 0.0, 100.0, 0.0, 0.0, 0.0])
    target = Trajectory(np.array([0.0, 20.0]), np.vstack((target_state, target_state)))
    model = ModelMortarPocisku(
        predkosc_wylotowa=100.0,
        konfiguracja=KonfiguracjaMortara(czas_lotu_max=20.0, promien_przechwycenia=30.0),
    )
    solution = model.wyznacz_celowanie(target, 0.0, (0.0, 0.0, 0.0), 20.0)
    assert solution is not None
    assert solution.blad_przechwycenia <= 30.0

    with_wind = ModelMortarPocisku(
        predkosc_wylotowa=100.0,
        konfiguracja=KonfiguracjaMortara(
                czas_lotu_max=20.0, promien_przechwycenia=30.0, wiatr=(0.0, 10.0, 0.0)
        ),
    )
    wind_solution = with_wind.wyznacz_celowanie(target, 0.0, (0.0, 0.0, 0.0), 20.0)
    assert wind_solution is not None
    assert not np.allclose(solution.predkosc_poczatkowa, wind_solution.predkosc_poczatkowa)


def test_model_mortar_raportuje_brak_rozwiazania() -> None:
    state = np.array([1000.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    target = Trajectory(np.array([0.0, 20.0]), np.vstack((state, state)))
    model = ModelMortarPocisku(
        predkosc_wylotowa=100.0,
        konfiguracja=KonfiguracjaMortara(czas_lotu_max=20.0, promien_przechwycenia=1.0),
    )

    assert model.wyznacz_celowanie(target, 0.0, (0.0, 0.0, 0.0), 20.0) is None
    assert model.ostatni_powod is not None


def test_model_mortar_odrzuca_lot_konczacy_sie_przed_przechwyceniem() -> None:
    state = np.array([100.0, 0.0, 100.0, 0.0, 0.0, 0.0])
    target = Trajectory(np.array([0.0, 20.0]), np.vstack((state, state)))
    model = ModelZPrzedwczesnymUpadkiem(
        predkosc_wylotowa=100.0,
        konfiguracja=KonfiguracjaMortara(czas_lotu_max=20.0, promien_przechwycenia=30.0),
    )

    assert model.wyznacz_celowanie(target, 0.0, (0.0, 0.0, 0.0), 20.0) is None
    assert model.ostatni_powod == "pocisk zakończył lot przed planowanym czasem przechwycenia"

@pytest.mark.parametrize("koniec_toru", [0.07, 0.08])
def test_model_mortar_odrzuca_okno_za_krotkie_dla_optymalizatora(koniec_toru: float) -> None:
    pytest.importorskip("scipy.optimize")
    stan = np.array([0.0, 100.0, 100.0, 0.0, 0.0, 0.0])
    tor = Trajectory(np.array([0.0, koniec_toru]), np.vstack((stan, stan)))
    model = ModelMortarPocisku(predkosc_wylotowa=100.0)

    assert model.wyznacz_celowanie(tor, 0.0, (0.0, 0.0, 0.0), 1.0) is None
    assert model.ostatni_powod == "brak czasu na przechwycenie"
