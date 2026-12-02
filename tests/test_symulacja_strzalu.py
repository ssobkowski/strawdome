import numpy as np
import pytest

from strawdome.dzialko.dzialko import Strzal
from strawdome.dzialko.symulacja_strzalu import (
    ParametryPocisku,
    lot_pocisku,
    sprawdz_trafienie,
)
from strawdome.physics import Trajectory


def ruchomy_cel_w_punkcie(punkt: np.ndarray, t: float) -> Trajectory:
    czasy = np.array([t - 1.0, t, t + 1.0])
    przesuniecie = np.array([0.0, 10.0, 0.0])
    pozycje = np.array([punkt - przesuniecie, punkt, punkt + przesuniecie])
    predkosci = np.tile([0, 10, 0], (3, 1))
    return Trajectory(czasy, np.column_stack((pozycje, predkosci)))


def test_pocisk_spotyka_ruchomy_cel() -> None:
    strzal = Strzal(3.0, 7, (0.0, 0.0, 0.0), 90.0, 45.0)
    pocisk = lot_pocisku(strzal, ParametryPocisku(predkosc=100.0, dt=0.1))
    po_sekundzie = pocisk.sample(np.array([4.0]))[0, :3]
    assert po_sekundzie[0] == pytest.approx(100 / np.sqrt(2), abs=0.01)
    assert po_sekundzie[1] == pytest.approx(0.0, abs=0.01)
    assert po_sekundzie[2] == pytest.approx(100 / np.sqrt(2) - 9.80665 / 2, abs=0.01)
    t = 5.0
    punkt = pocisk.sample(np.array([t]))[0, :3]
    cel = ruchomy_cel_w_punkcie(punkt, t)

    wynik = sprawdz_trafienie(pocisk, cel, promien_celu=0.5, promien_pocisku=0.015)
    assert wynik.trafiony
    assert wynik.czas_najblizszy == 5.0
    assert wynik.odleglosc_min is not None and wynik.odleglosc_min < 1e-8


def test_odlegly_cel_nie_jest_trafiony() -> None:
    strzal = Strzal(0.0, 2, (0.0, 0.0, 0.0), 90.0, 45.0)
    pocisk = lot_pocisku(strzal, ParametryPocisku(predkosc=100.0))
    cel = ruchomy_cel_w_punkcie(np.array([1000.0, 1000.0, 1000.0]), 2.0)
    wynik = sprawdz_trafienie(pocisk, cel, promien_celu=0.5, promien_pocisku=0.015)
    assert not wynik.trafiony
    assert wynik.odleglosc_min is not None and wynik.odleglosc_min > 5.0


def test_trafienie_miedzy_zapisanymi_probkami() -> None:
    czasy = np.array([0.0, 1.0])
    pocisk = Trajectory(
        czasy,
        np.array([[-1, 0, 10, 2, 0, 0], [1, 0, 10, 2, 0, 0]], dtype=float),
    )
    cel = Trajectory(
        czasy,
        np.array([[0, -1, 10, 0, 2, 0], [0, 1, 10, 0, 2, 0]], dtype=float),
    )
    wynik = sprawdz_trafienie(pocisk, cel, promien_celu=0.05, promien_pocisku=0.015)
    assert wynik.trafiony
    assert wynik.czas_najblizszy == pytest.approx(0.5)
    assert wynik.odleglosc_min == pytest.approx(0.0)

    # Przesunięcie celu o metr przekracza sumę promieni 0,065 m.
    przesuniete_stany = cel.states.copy()
    przesuniete_stany[:, 2] += 1.0
    cel_obok = Trajectory(czasy, przesuniete_stany)
    wynik_obok = sprawdz_trafienie(pocisk, cel_obok, promien_celu=0.05, promien_pocisku=0.015)
    assert not wynik_obok.trafiony
    assert wynik_obok.odleglosc_min == pytest.approx(1.0)


def test_brak_wspolnego_czasu() -> None:
    strzal = Strzal(10.0, 1, (0.0, 0.0, 0.0), 90.0, 45.0)
    pocisk = lot_pocisku(strzal, ParametryPocisku(predkosc=100.0))
    cel = ruchomy_cel_w_punkcie(np.array([0.0, 0.0, 100.0]), 1.0)
    wynik = sprawdz_trafienie(pocisk, cel, promien_celu=0.5, promien_pocisku=0.015)
    assert not wynik.trafiony
    assert wynik.czas_najblizszy is None
    assert wynik.odleglosc_min is None
