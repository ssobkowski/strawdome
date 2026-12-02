"""Testy produkcyjnej granicy integracyjnej działka."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from strawdome.dzialko import (
    Dzialko,
    PrognozaCelu,
    StatusWynikuStrzalu,
    SterownikDzialka,
    UproszczonyModelPocisku,
    WynikStrzalu,
)
from strawdome.physics import Trajectory


def prognoza(cel_id: int, czas: float = 0.0, strata: float = 1.0) -> PrognozaCelu:
    stan = np.array([100.0, 0.0, 100.0, 0.0, 0.0, 0.0])
    tor = Trajectory(np.array([0.0, 20.0]), np.vstack((stan, stan)))
    return PrognozaCelu(
        cel_id=cel_id,
        klasa="rocket_short",
        tor=tor,
        czas_otrzymania=czas,
        strefa="city",
        wartosc_strat=strata,
    )


def sterownik() -> SterownikDzialka:
    return SterownikDzialka(
        Dzialko(),
        UproszczonyModelPocisku(predkosc_wylotowa=100.0, czas_lotu_max=10.0),
    )


def test_przyjmuje_wiele_prognoz_i_nie_usuwa_brakujacego_celu() -> None:
    s = sterownik()
    s.przetworz_prognozy(0.0, [prognoza(1, strata=1.0), prognoza(2, strata=5.0)])
    assert s.decyzja.kolejnosc_celow == (2, 1)

    s.przetworz_prognozy(1.0, [prognoza(1, czas=1.0)])
    assert set(s.decyzja.kolejnosc_celow) == {1, 2}


def test_spozniona_prognoza_nie_nadpisuje_nowszej_i_usuniecie_jest_jawne() -> None:
    s = sterownik()
    s.przetworz_prognozy(0.0, [prognoza(7, czas=5.0, strata=10.0)])
    s.przetworz_prognozy(1.0, [prognoza(7, czas=2.0, strata=1.0)])
    assert s.decyzja.oceny[0].oczekiwana_redukcja_strat == 10.0

    s.usun_prognoze(2.0, 7)
    s.przetworz_zdarzenia_do(2.0)
    assert s.decyzja.kolejnosc_celow == ()


def test_wielu_producentow_moze_publikowac_zdarzenia() -> None:
    s = sterownik()
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(
            executor.map(
                lambda cel_id: s.opublikuj_prognozy(0.0, [prognoza(cel_id)]),
                range(8),
            )
        )

    s.przetworz_zdarzenia_do(0.0)
    assert {ocena.cel_id for ocena in s.decyzja.oceny} == set(range(8))


def test_duplikat_celu_w_pakiecie_jest_odrzucony() -> None:
    s = sterownik()
    with pytest.raises(ValueError, match="powtórzony"):
        s.opublikuj_prognozy(0.0, [prognoza(1), prognoza(1)])


def test_drugi_konsument_nie_modyfikuje_planisty() -> None:
    s = sterownik()
    s.opublikuj_prognozy(0.0, [prognoza(1)])
    s.przetworz_zdarzenia_do(0.0)

    with ThreadPoolExecutor(max_workers=1) as executor:
        blad = executor.submit(s.przetworz_zdarzenia_do, 0.0).exception()
    assert isinstance(blad, RuntimeError)


def test_aktywny_strzal_blokuje_drugi_i_hit_neutralizuje_cel() -> None:
    s = sterownik()
    s.przetworz_prognozy(0.0, [prognoza(3)])
    komenda = s.krok_do(4.0)[0]
    assert s.decyzja.wybrany_cel_id is None

    s.opublikuj_wynik(
        WynikStrzalu(
            strzal_id=komenda.strzal_id,
            cel_id=komenda.cel_id,
            czas=4.0,
            status=StatusWynikuStrzalu.TRAFIENIE,
        )
    )
    s.przetworz_zdarzenia_do(4.0)
    assert s.decyzja.wybrany_cel_id is None
    assert s.decyzja.oceny[0].powod_odrzucenia == "cel zneutralizowany"


def test_cancelled_nie_neutralizuje_celu() -> None:
    s = sterownik()
    s.przetworz_prognozy(0.0, [prognoza(4)])
    komenda = s.krok_do(4.0)[0]
    s.opublikuj_wynik(
        WynikStrzalu(
            strzal_id=komenda.strzal_id,
            cel_id=komenda.cel_id,
            czas=4.0,
            status=StatusWynikuStrzalu.ANULOWANY,
        )
    )
    s.przetworz_zdarzenia_do(4.0)
    assert s.decyzja.wybrany_cel_id == 4


def test_komendy_maja_unikalne_id_i_rosnacy_czas() -> None:
    s = sterownik()
    s.przetworz_prognozy(0.0, [prognoza(5)])
    pierwsza = s.krok_do(4.0)[0]
    s.opublikuj_wynik(
        WynikStrzalu(
            strzal_id=pierwsza.strzal_id,
            cel_id=5,
            czas=4.0,
            status=StatusWynikuStrzalu.CHYBIENIE,
        )
    )
    s.przetworz_zdarzenia_do(4.0)
    druga = s.krok_do(8.0)[0]

    assert druga.strzal_id != pierwsza.strzal_id
    assert druga.czas > pierwsza.czas
