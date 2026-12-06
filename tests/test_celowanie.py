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
