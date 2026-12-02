import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

import strawdome.dzialko.integracja as modul_integracji
from strawdome.dzialko import (
    Dzialko,
    KonfiguracjaIntegracji,
    KonfiguracjaLokalnejFizyki,
    KonfiguracjaPlanisty,
    PlanistaObrony,
    SterownikObrony,
    uruchom_lokalna_symulacje,
    zapisz_przebieg_jsonl,
)
from strawdome.physics import GRAVITY, Trajectory, simulate
from strawdome.prediction.predictor import Prediction
from strawdome.radar import Measurement, RadarConfig, RadarDetection, RadarScan
from strawdome.scenario import ProtectedZone, Scenario, ScenarioConfig, ThreatRecord
from strawdome.threats import Threat


class StalyKlasyfikator:
    classes_ = np.array(["mortar"])

    def predict_proba(self, cechy: np.ndarray) -> np.ndarray:
        return np.ones((len(cechy), 1))


def test_sterownik_przetwarza_pomiary_przyczynowo_i_wystawia_plan() -> None:
    strefa = ProtectedZone("city", (0.0, 0.0), 3_000.0)
    radar = RadarConfig(scan_period=0.5, position_std=0.1)
    planista = PlanistaObrony(
        Dzialko(), KonfiguracjaPlanisty(predkosc_pocisku=500.0, czas_lotu_max=20.0)
    )
    sterownik = SterownikObrony(
        StalyKlasyfikator(),
        (strefa,),
        planista,
        radar_config=radar,
    )

    aktualizacja = None
    for t in (0.0, 0.5, 1.0):
        pozycja = np.array([-1000.0 + 100.0 * t, 0.0, 500.0 - 4.903325 * t**2])
        aktualizacja = sterownik.przetworz_skan(
            RadarScan(t, (RadarDetection(7, Measurement(t, pozycja)),))
        )

    assert aktualizacja is not None
    assert aktualizacja.czas == 1.0
    assert aktualizacja.sledzenia[0].cel_id == 7
    assert aktualizacja.sledzenia[0].liczba_pomiarow == 3
    assert aktualizacja.sledzenia[0].klasa == "mortar"
    assert aktualizacja.sledzenia[0].strefa == "city"
    assert aktualizacja.decyzja.wybrany_cel_id == 7


def _prosty_scenariusz() -> Scenario:
    strefa = ProtectedZone("city", (0.0, 0.0), 3_000.0)
    konfiguracja = ScenarioConfig(zones=(strefa,), salvo_size=(1, 1), wind_speed=(0.0, 0.0))
    stan = np.array([-1000.0, 0.0, 500.0, 100.0, 0.0, 0.0])

    def pochodna(_t: float, s: np.ndarray) -> np.ndarray:
        return np.concatenate((s[3:], GRAVITY))

    trajektoria = simulate(pochodna, stan, dt=0.02, t_max=30.0)
    rekord = ThreatRecord(
        target_id=0,
        threat=cast(Threat, SimpleNamespace(kind="mortar")),
        trajectory=trajektoria,
        hit_zone="city",
    )
    return Scenario(0, konfiguracja, np.zeros(3), [rekord])


def test_lokalna_symulacja_spina_caly_lancuch_i_zapisuje_telemetrie(
    tmp_path: Path,
) -> None:
    przebieg = uruchom_lokalna_symulacje(
        _prosty_scenariusz(),
        StalyKlasyfikator(),
        np.random.default_rng(4),
        radar_config=RadarConfig(scan_period=0.5, position_std=0.1),
        konfiguracja_planisty=KonfiguracjaPlanisty(
            predkosc_pocisku=500.0, czas_lotu_max=20.0
        ),
        konfiguracja_integracji=KonfiguracjaIntegracji(
            wartosci_stref={"city": 10.0}
        ),
        konfiguracja_fizyki=KonfiguracjaLokalnejFizyki(promien_neutralizacji=50.0),
    )

    assert przebieg.komendy
    assert przebieg.wyniki
    assert len(przebieg.wyniki) == len(przebieg.komendy)
    assert przebieg.trafienia >= 1
    assert przebieg.zneutralizowane == (0,)
    assert przebieg.niezneutralizowane_zagrozenia == ()

    sciezka = tmp_path / "telemetria.jsonl"
    zapisz_przebieg_jsonl(przebieg, sciezka)
    zdarzenia = [json.loads(wiersz) for wiersz in sciezka.read_text(encoding="utf-8").splitlines()]
    typy = {zdarzenie["typ"] for zdarzenie in zdarzenia}
    assert {"stan_systemu", "komenda_strzalu", "wynik_strzalu", "podsumowanie"} <= typy
    assert zdarzenia[-1]["typ"] == "podsumowanie"
    assert zdarzenia[-1]["anulowane"] == 0


def test_lokalna_symulacja_domyka_wyniki_ponowien_po_chybieniu() -> None:
    przebieg = uruchom_lokalna_symulacje(
        _prosty_scenariusz(),
        StalyKlasyfikator(),
        np.random.default_rng(4),
        radar_config=RadarConfig(scan_period=0.5, position_std=0.1),
        konfiguracja_planisty=KonfiguracjaPlanisty(
            predkosc_pocisku=500.0,
            czas_lotu_max=20.0,
            maksymalna_liczba_strzalow_na_cel=2,
        ),
        konfiguracja_integracji=KonfiguracjaIntegracji(
            wartosci_stref={"city": 10.0}
        ),
        konfiguracja_fizyki=KonfiguracjaLokalnejFizyki(
            promien_neutralizacji=0.001,
            cd_pocisku=10.0,
        ),
    )

    assert len(przebieg.komendy) == 2
    assert len(przebieg.wyniki) == 2
    assert przebieg.chybienia == 2


def test_sterownik_odrzuca_nieprawidlowy_wektor_wiatru() -> None:
    planista = PlanistaObrony(Dzialko())

    with pytest.raises(ValueError, match="trzy skończone"):
        SterownikObrony(
            StalyKlasyfikator(),
            (),
            planista,
            wiatr=(1.0, 2.0),
        )


def test_sterownik_odrzuca_dwie_detekcje_tego_samego_celu_w_skanie() -> None:
    sterownik = SterownikObrony(StalyKlasyfikator(), (), PlanistaObrony(Dzialko()))
    pomiar = Measurement(0.0, np.zeros(3))
    skan = RadarScan(
        0.0,
        (RadarDetection(1, pomiar), RadarDetection(1, pomiar)),
    )

    with pytest.raises(ValueError, match="więcej niż jedną detekcję"):
        sterownik.przetworz_skan(skan)


def test_sterownik_respektuje_skonfigurowane_minimum_pomiarow() -> None:
    strefa = ProtectedZone("city", (0.0, 0.0), 3_000.0)
    sterownik = SterownikObrony(
        StalyKlasyfikator(),
        (strefa,),
        PlanistaObrony(Dzialko()),
        radar_config=RadarConfig(scan_period=0.5, position_std=0.1),
        konfiguracja=KonfiguracjaIntegracji(minimalna_liczba_pomiarow=5),
    )

    aktualizacja = None
    for indeks in range(5):
        t = indeks * 0.5
        pozycja = np.array([-1000.0 + 100.0 * t, 0.0, 500.0 - 4.903325 * t**2])
        aktualizacja = sterownik.przetworz_skan(
            RadarScan(t, (RadarDetection(7, Measurement(t, pozycja)),))
        )
        if indeks < 4:
            assert aktualizacja.sledzenia[0].klasa is None

    assert aktualizacja is not None
    assert aktualizacja.sledzenia[0].klasa == "mortar"


def test_sterownik_pomija_zakonczony_tor_predykcji(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def zakonczona_predykcja(estymata, _strefy, *, history):
        del history
        czasy = np.array([estymata.t, estymata.t])
        stany = np.tile(estymata.state, (2, 1))
        tor = Trajectory(czasy, stany)
        return Prediction(tor, tor.impact_point, tor.impact_time, "city")

    monkeypatch.setattr(modul_integracji, "predict", zakonczona_predykcja)
    sterownik = SterownikObrony(
        StalyKlasyfikator(),
        (ProtectedZone("city", (0.0, 0.0), 3_000.0),),
        PlanistaObrony(Dzialko()),
        radar_config=RadarConfig(scan_period=0.5, position_std=0.1),
    )

    aktualizacja = None
    for t in (0.0, 0.5, 1.0):
        pozycja = np.array([-1000.0 + 100.0 * t, 0.0, 500.0 - 4.903325 * t**2])
        aktualizacja = sterownik.przetworz_skan(
            RadarScan(t, (RadarDetection(7, Measurement(t, pozycja)),))
        )

    assert aktualizacja is not None
    assert aktualizacja.sledzenia[0].klasa == "mortar"
    assert aktualizacja.decyzja.wybrany_cel_id is None
