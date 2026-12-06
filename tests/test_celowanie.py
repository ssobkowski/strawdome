import numpy as np

from strawdome.dzialko.celowanie import wyznacz_celowanie
from strawdome.dzialko.dzialko import Strzal
from strawdome.dzialko.symulacja_strzalu import (
    ParametryPocisku,
    lot_pocisku,
    sprawdz_trafienie,
)
from strawdome.physics import Trajectory


def test_celowanie_spotyka_ruchomy_cel() -> None:
    czasy = np.array([0.0, 10.0])
    stany = np.array([[100, -50, 100, 0, 10, 0], [100, 50, 100, 0, 10, 0]], dtype=float)
    cel = Trajectory(czasy, stany)
    wynik = wyznacz_celowanie(cel, 0.0, (0.0, 0.0, 0.0), predkosc_pocisku=100.0)
    assert wynik is not None
    strzal = Strzal(0.0, 1, (0.0, 0.0, 0.0), wynik.azymut, wynik.kat_lufy)
    pocisk = lot_pocisku(strzal, ParametryPocisku(predkosc=100.0, dt=0.01))
    trafienie = sprawdz_trafienie(pocisk, cel, promien_celu=0.5, promien_pocisku=0.015)
    assert trafienie.trafiony


def test_brak_rozwiazania_dla_zbyt_wolnego_pocisku() -> None:
    czasy = np.array([0.0, 1.0])
    stany = np.array([[1000, 0, 100, 0, 0, 0], [1000, 0, 100, 0, 0, 0]], dtype=float)
    cel = Trajectory(czasy, stany)
    assert wyznacz_celowanie(cel, 0.0, (0.0, 0.0, 0.0), predkosc_pocisku=10.0) is None


def test_celowanie_znajduje_wysoki_tor_gdy_niski_byl_przed_poczatkiem_szukania() -> None:
    czasy = np.array([0.0, 30.0])
    stan = np.array([1.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    cel = Trajectory(czasy, np.vstack((stan, stan)))

    wynik = wyznacz_celowanie(
        cel,
        0.0,
        (0.0, 0.0, 0.0),
        predkosc_pocisku=100.0,
        czas_lotu_max=30.0,
    )

    assert wynik is not None
    assert wynik.czas_spotkania > 10.0
    assert wynik.kat_lufy > 80.0


def test_celowanie_moze_wybrac_niski_albo_wysoki_tor() -> None:
    czasy = np.array([0.0, 25.0])
    stan = np.array([100.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    cel = Trajectory(czasy, np.vstack((stan, stan)))

    niski = wyznacz_celowanie(
        cel, 0.0, (0.0, 0.0, 0.0), predkosc_pocisku=100.0, preferencja_toru="niski"
    )
    wysoki = wyznacz_celowanie(
        cel, 0.0, (0.0, 0.0, 0.0), predkosc_pocisku=100.0, preferencja_toru="wysoki"
    )

    assert niski is not None and wysoki is not None
    assert niski.wariant_toru == "niski"
    assert wysoki.wariant_toru == "wysoki"
    assert niski.czas_spotkania < wysoki.czas_spotkania


def test_celowanie_uwzglednia_opcjonalny_wiatr() -> None:
    czasy = np.array([0.0, 20.0])
    stan = np.array([200.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    cel = Trajectory(czasy, np.vstack((stan, stan)))

    bez_wiatru = wyznacz_celowanie(cel, 0.0, (0.0, 0.0, 0.0), 100.0, 20.0)
    z_wiatrem = wyznacz_celowanie(
        cel, 0.0, (0.0, 0.0, 0.0), 100.0, 20.0, wiatr=(10.0, 0.0, 0.0)
    )

    assert bez_wiatru is not None and z_wiatrem is not None
    assert not np.allclose(bez_wiatru.predkosc_poczatkowa, z_wiatrem.predkosc_poczatkowa)
