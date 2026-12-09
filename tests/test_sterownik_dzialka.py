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


def test_ostrzelany_cel_nie_dostaje_drugiej_komendy() -> None:
    s = sterownik()
    s.przetworz_prognozy(0.0, [prognoza(3)])
    komenda = s.krok_do(4.0)[0]
    assert s.decyzja.wybrany_cel_id is None
    assert komenda.cel_id == 3
    assert s.krok_do(8.0) == ()


def test_komendy_maja_unikalne_id_i_rosnacy_czas() -> None:
    s = sterownik()
    s.przetworz_prognozy(0.0, [prognoza(5)])
    pierwsza = s.krok_do(4.0)[0]
    assert pierwsza.strzal_id == 0
    assert s.krok_do(8.0) == ()


def test_chybienie_odblokowuje_cel_do_ponownej_oceny() -> None:
    s = sterownik()
    s.przetworz_prognozy(0.0, [prognoza(9)])
    pierwsza = s.krok_do(4.0)[0]

    s.zarejestruj_wynik(
        WynikStrzalu(pierwsza.strzal_id, pierwsza.cel_id, 8.0, StatusWynikuStrzalu.CHYBIENIE)
    )
    druga = s.pobierz_komendy()[0]
    assert druga.cel_id == 9
    assert druga.strzal_id == 1
    assert s.krok_do(12.0) == ()


def test_trafienie_konczy_cel_i_nie_planowanej_kolejnej_komendy() -> None:
    s = sterownik()
    s.przetworz_prognozy(0.0, [prognoza(10)])
    pierwsza = s.krok_do(4.0)[0]

    s.zarejestruj_wynik(
        WynikStrzalu(pierwsza.strzal_id, pierwsza.cel_id, 8.0, StatusWynikuStrzalu.TRAFIENIE)
    )
    assert s.decyzja.wybrany_cel_id is None
    assert s.krok_do(20.0) == ()
