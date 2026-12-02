import math

import numpy as np
import pytest

from strawdome.dzialko import (
    Dzialko,
    KonfiguracjaPlanisty,
    PlanistaObrony,
    PrognozaCelu,
    StatusDzialka,
    StatusWynikuStrzalu,
    WynikStrzalu,
    wyznacz_celowanie,
)
from strawdome.physics import Trajectory


def nieruchomy_cel(
    cel_id: int,
    punkt: tuple[float, float, float],
    strata: float,
    klasa: str = "rocket_short",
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


def test_chybienie_przywraca_cel_a_trafienie_oznacza_go_jako_zneutralizowany() -> None:
    planista = PlanistaObrony(
        Dzialko(),
        KonfiguracjaPlanisty(predkosc_pocisku=100.0, czas_lotu_max=10.0),
    )
    cel = nieruchomy_cel(3, (100.0, 0.0, 100.0), 5.0)
    planista.aktualizuj_prognozy([cel])
    (pierwsza,) = planista.krok(4.0)
    assert planista.decyzja.wybrany_cel_id is None

    decyzja = planista.zglos_wynik(
        WynikStrzalu(
            strzal_id=pierwsza.strzal_id,
            cel_id=3,
            czas=4.0,
            status=StatusWynikuStrzalu.CHYBIENIE,
        )
    )
    assert decyzja.wybrany_cel_id == 3

    (druga,) = planista.krok(3.0)
    decyzja = planista.zglos_wynik(
        WynikStrzalu(
            strzal_id=druga.strzal_id,
            cel_id=3,
            czas=7.0,
            status=StatusWynikuStrzalu.TRAFIENIE,
        )
    )
    assert decyzja.wybrany_cel_id is None
    assert decyzja.kolejnosc_celow == ()
    assert decyzja.oceny[0].powod_odrzucenia == "cel zneutralizowany"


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


def test_planista_respektuje_limit_strzalow_do_jednego_celu() -> None:
    planista = PlanistaObrony(
        Dzialko(),
        KonfiguracjaPlanisty(
            predkosc_pocisku=100.0,
            czas_lotu_max=10.0,
            maksymalna_liczba_strzalow_na_cel=1,
        ),
    )
    planista.aktualizuj_prognozy([nieruchomy_cel(4, (100.0, 0.0, 100.0), 5.0)])
    (komenda,) = planista.krok(4.0)

    decyzja = planista.zglos_wynik(
        WynikStrzalu(
            strzal_id=komenda.strzal_id,
            cel_id=4,
            czas=4.0,
            status=StatusWynikuStrzalu.CHYBIENIE,
        )
    )

    assert decyzja.wybrany_cel_id is None
    assert "limit strzałów" in (decyzja.oceny[0].powod_odrzucenia or "")


def test_utrata_prognozy_nie_usuwa_aktywnego_zaangazowania() -> None:
    planista = PlanistaObrony(
        Dzialko(),
        KonfiguracjaPlanisty(predkosc_pocisku=100.0, czas_lotu_max=10.0),
    )
    cel = nieruchomy_cel(3, (100.0, 0.0, 100.0), 5.0)
    planista.aktualizuj_prognozy([cel])
    (komenda,) = planista.krok(4.0)

    planista.usun_prognoze(3)
    decyzja = planista.aktualizuj_prognozy([cel])

    assert komenda.strzal_id in planista.aktywne_strzaly
    assert decyzja.wybrany_cel_id is None
    assert decyzja.oceny[0].powod_odrzucenia == "oczekiwanie na wynik aktywnego strzału"
    assert planista.krok(1.0) == ()


def test_planista_odrzuca_wynik_z_nieprawidlowym_czasem() -> None:
    planista = PlanistaObrony(
        Dzialko(),
        KonfiguracjaPlanisty(predkosc_pocisku=100.0, czas_lotu_max=10.0),
    )
    planista.aktualizuj_prognozy([nieruchomy_cel(3, (100.0, 0.0, 100.0), 5.0)])
    (komenda,) = planista.krok(4.0)

    with pytest.raises(ValueError, match="poprzedzać komendy"):
        planista.zglos_wynik(
            WynikStrzalu(
                strzal_id=komenda.strzal_id,
                cel_id=3,
                czas=komenda.czas - 0.1,
                status=StatusWynikuStrzalu.CHYBIENIE,
            )
        )
    with pytest.raises(ValueError, match="przesunąć zegar"):
        planista.zglos_wynik(
            WynikStrzalu(
                strzal_id=komenda.strzal_id,
                cel_id=3,
                czas=planista.dzialko.czas + 1.0,
                status=StatusWynikuStrzalu.CHYBIENIE,
            )
        )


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
