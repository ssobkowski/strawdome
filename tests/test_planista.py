import math
from dataclasses import replace

import numpy as np
import pytest

from strawdome.dzialko import (
    Dzialko,
    KonfiguracjaPlanisty,
    PlanistaObrony,
    PrognozaCelu,
    StatusDzialka,
    wyznacz_celowanie,
)
from strawdome.physics import Trajectory


def nieruchomy_cel(
    cel_id: int,
    punkt: tuple[float, float, float],
    strata: float,
    klasa: str = "rocket_short",
    czas_do_uderzenia: float | None = None,
) -> PrognozaCelu:
    czasy = np.array([0.0, 20.0])
    stan = np.array([*punkt, 0.0, 0.0, 0.0])
    tor = Trajectory(czasy, np.vstack((stan, stan)))
    return PrognozaCelu(
        cel_id=cel_id,
        klasa=klasa,
        tor=tor,
        czas_otrzymania=0.0,
        strefa="city",
        wartosc_strat=strata,
        czas_do_uderzenia=czas_do_uderzenia,
    )


def test_planista_wybiera_najwazniejszy_cel_i_generuje_komende() -> None:
    dzialko = Dzialko(dzialko_id=4)
    planista = PlanistaObrony(
        dzialko,
        KonfiguracjaPlanisty(predkosc_pocisku=100.0, czas_lotu_max=10.0),
    )
    wazny = nieruchomy_cel(7, (100.0, 0.0, 100.0), 10.0)
    mniej_wazny = nieruchomy_cel(8, (100.0, 0.0, 100.0), 1.0)

    decyzja = planista.aktualizuj_prognozy([mniej_wazny, wazny])

    assert decyzja.wybrany_cel_id == 7
    assert decyzja.kolejnosc_celow == (7, 8)
    assert planista.stan_dzialka().cel_id == 7
    assert planista.stan_dzialka().status is StatusDzialka.OBRACANIE

    komendy = planista.krok(4.0)

    assert len(komendy) == 1
    komenda = komendy[0]
    assert komenda.strzal_id == 0
    assert komenda.dzialko_id == 4
    assert komenda.cel_id == 7
    assert math.isclose(np.linalg.norm(komenda.predkosc_poczatkowa), 100.0)
    assert komenda.przewidywany_czas_przechwycenia > komenda.czas


def test_planista_odrzuca_obiekt_spoza_strefy() -> None:
    planista = PlanistaObrony(Dzialko())
    cel = nieruchomy_cel(1, (100.0, 0.0, 100.0), 10.0)
    nieszkodliwy = PrognozaCelu(
        cel_id=cel.cel_id,
        klasa=cel.klasa,
        tor=cel.tor,
        czas_otrzymania=cel.czas_otrzymania,
        strefa=None,
        wartosc_strat=cel.wartosc_strat,
    )

    decyzja = planista.aktualizuj_prognozy([nieszkodliwy])

    assert decyzja.wybrany_cel_id is None
    assert not decyzja.oceny[0].mozna_przechwycic
    assert "poza chronioną strefą" in (decyzja.oceny[0].powod_odrzucenia or "")


def test_waga_klasy_wplywa_na_kolejnosc() -> None:
    planista = PlanistaObrony(
        Dzialko(),
        KonfiguracjaPlanisty(
            predkosc_pocisku=100.0,
            czas_lotu_max=10.0,
            wagi_klas={"mortar": 0.5, "rocket_long": 2.0},
        ),
    )
    punkt = (100.0, 0.0, 100.0)

    decyzja = planista.aktualizuj_prognozy(
        [
            nieruchomy_cel(1, punkt, 1.0, "mortar"),
            nieruchomy_cel(2, punkt, 1.0, "rocket_long"),
        ]
    )

    assert decyzja.kolejnosc_celow == (2, 1)


def test_planista_wazy_ryzyko_pelnym_rozkladem_klas() -> None:
    planista = PlanistaObrony(
        Dzialko(),
        KonfiguracjaPlanisty(
            predkosc_pocisku=100.0,
            czas_lotu_max=10.0,
            wagi_klas={"mortar": 1.0, "rocket_long": 5.0},
        ),
    )
    pewny = nieruchomy_cel(1, (100.0, 0.0, 100.0), 1.0, "mortar")
    niepewny = PrognozaCelu(
        cel_id=2,
        klasa="mortar",
        tor=pewny.tor,
        czas_otrzymania=0.0,
        strefa="city",
        prawdopodobienstwa_klas={"mortar": 0.25, "rocket_long": 0.75},
    )

    decyzja = planista.aktualizuj_prognozy([pewny, niepewny])

    assert decyzja.kolejnosc_celow == (2, 1)


def test_planista_uwzglednia_czas_do_uderzenia() -> None:
    planista = PlanistaObrony(
        Dzialko(), KonfiguracjaPlanisty(predkosc_pocisku=100.0, czas_lotu_max=10.0)
    )
    decyzja = planista.aktualizuj_prognozy(
        [
            nieruchomy_cel(1, (100.0, 0.0, 100.0), 1.0, czas_do_uderzenia=100.0),
            nieruchomy_cel(2, (100.0, 0.0, 100.0), 1.0, czas_do_uderzenia=2.0),
        ]
    )

    assert decyzja.wybrany_cel_id == 2


def test_planista_w_trybie_ryzyka_preferuje_duze_ryzyko_nieprzechwycenia() -> None:
    planista = PlanistaObrony(
        Dzialko(),
        KonfiguracjaPlanisty(
            predkosc_pocisku=100.0,
            czas_lotu_max=10.0,
            tryb_oceny="ryzyko",
            waga_pilnosci=0.0,
            waga_bliskosci_strefy=0.0,
            waga_czasu_obrotu=0.0,
            waga_czasu_lotu=0.0,
        ),
    )
    punkt = (100.0, 0.0, 100.0)
    duze_ryzyko = PrognozaCelu(
        cel_id=1,
        klasa="rocket_short",
        tor=nieruchomy_cel(1, punkt, 1.0).tor,
        czas_otrzymania=0.0,
        strefa="city",
        wartosc_strat=10.0,
        prawdopodobienstwo_przechwycenia=0.1,
    )
    male_ryzyko = PrognozaCelu(
        cel_id=2,
        klasa="rocket_short",
        tor=nieruchomy_cel(2, punkt, 1.0).tor,
        czas_otrzymania=0.0,
        strefa="city",
        wartosc_strat=10.0,
        prawdopodobienstwo_przechwycenia=0.9,
    )

    decyzja = planista.aktualizuj_prognozy([male_ryzyko, duze_ryzyko])

    assert decyzja.wybrany_cel_id == 1


def test_decyzja_planisty_ma_aktualny_czas_bez_dostepnego_planu() -> None:
    planista = PlanistaObrony(Dzialko())

    assert planista.krok(1.5) == ()
    assert planista.decyzja.czas == pytest.approx(1.5)


def test_planista_wykonuje_natychmiast_strzal_gdy_lufa_jest_juz_ustawiona() -> None:
    dzialko = Dzialko()
    cel = nieruchomy_cel(7, (0.0, 100.0, 100.0), 5.0)
    celowanie = wyznacz_celowanie(cel.tor, 0.0, dzialko.pozycja, 100.0, 10.0)
    assert celowanie is not None
    dzialko.ustaw_katy(celowanie.azymut, celowanie.kat_lufy)
    dzialko.krok(dzialko.czas_obrotu_do(celowanie.azymut, celowanie.kat_lufy))
    planista = PlanistaObrony(
        dzialko,
        KonfiguracjaPlanisty(predkosc_pocisku=100.0, czas_lotu_max=10.0),
    )
    planista.aktualizuj_prognozy([cel])

    (komenda,) = planista.wykonaj_gotowe()

    assert komenda.czas == pytest.approx(dzialko.czas)
    assert komenda.cel_id == 7

def test_planista_przyjmuje_nowa_prognoze_po_wygasnieciu_poprzedniej() -> None:
    planista = PlanistaObrony(Dzialko())
    planista.krok(1.0)
    cel = nieruchomy_cel(7, (0.0, 100.0, 100.0), 5.0)
    wygasla = replace(cel, tor=Trajectory(np.array([0.0, 0.5]), cel.tor.states))

    decyzja = planista.aktualizuj_prognozy([wygasla])
    assert decyzja.wybrany_cel_id is None
    assert decyzja.oceny[0].powod_odrzucenia == "prognoza wygasła"

    aktualna = replace(cel, czas_otrzymania=1.0)
    decyzja = planista.aktualizuj_prognozy([aktualna])
    assert decyzja.wybrany_cel_id == cel.cel_id
