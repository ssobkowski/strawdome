"""Lot pocisku działka i sprawdzanie zbliżenia do celu."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from strawdome.physics import GRAVITY, Trajectory, air_density, drag_acceleration, simulate

from .dzialko import Strzal


@dataclass(frozen=True)
class ParametryPocisku:
    """Parametry fizyczne i numeryczne symulacji pocisku."""

    predkosc: float = 100.0
    masa: float = 1.0
    srednica: float = 0.03
    cd: float = 0.0
    dt: float = 0.02
    czas_max: float = 30.0

    def __post_init__(self) -> None:
        for nazwa in ("predkosc", "masa", "srednica", "dt", "czas_max"):
            wartosc = getattr(self, nazwa)
            if not math.isfinite(wartosc) or wartosc <= 0:
                raise ValueError(f"{nazwa} musi być skończone i dodatnie.")
        if not math.isfinite(self.cd) or self.cd < 0:
            raise ValueError("cd musi być skończone i nieujemne.")


@dataclass(frozen=True)
class WynikTrafienia:
    """Największe zbliżenie pocisku i celu."""

    trafiony: bool
    czas_najblizszy: float | None
    odleglosc_min: float | None


def _kierunek(azymut: float, kat_lufy: float) -> np.ndarray:
    cosinus_podniesienia = math.cos(kat_lufy)
    return np.array(
        [
            math.sin(azymut) * cosinus_podniesienia,
            math.cos(azymut) * cosinus_podniesienia,
            math.sin(kat_lufy),
        ]
    )


def lot_pocisku(strzal: Strzal, parametry: ParametryPocisku | None = None) -> Trajectory:
    """Zasymuluj lot pocisku od chwili i miejsca zapisanego w strzale."""
    parametry = parametry or ParametryPocisku()
    azymut = math.radians(strzal.azymut)
    kat_lufy = math.radians(strzal.kat_lufy)
    predkosc = parametry.predkosc * _kierunek(azymut, kat_lufy)
    stan_poczatkowy = np.concatenate((np.asarray(strzal.pozycja, dtype=float), predkosc))
    pole = math.pi * parametry.srednica**2 / 4

    def pochodna(_czas: float, stan: np.ndarray) -> np.ndarray:
        predkosc_chwilowa = stan[3:]
        opor = drag_acceleration(
            predkosc_chwilowa,
            air_density(float(stan[2])),
            cd=parametry.cd,
            area=pole,
            mass=parametry.masa,
        )
        return np.concatenate((predkosc_chwilowa, GRAVITY + opor))

    return simulate(
        pochodna,
        stan_poczatkowy,
        t0=strzal.czas,
        dt=parametry.dt,
        t_max=parametry.czas_max,
    )


def sprawdz_trafienie(
    pocisk: Trajectory,
    cel: Trajectory,
    *,
    promien_celu: float,
    promien_pocisku: float,
) -> WynikTrafienia:
    """Znajdź najmniejszą odległość w części wspólnej obu trajektorii."""
    for promien in (promien_celu, promien_pocisku):
        if not math.isfinite(promien) or promien < 0:
            raise ValueError("Promienie obiektów muszą być skończone i nieujemne.")

    start = max(float(pocisk.t[0]), float(cel.t[0]))
    koniec = min(float(pocisk.t[-1]), float(cel.t[-1]))
    if start > koniec:
        return WynikTrafienia(False, None, None)

    czasy = np.unique(
        np.concatenate(
            (
                [start, koniec],
                pocisk.t[(pocisk.t > start) & (pocisk.t < koniec)],
                cel.t[(cel.t > start) & (cel.t < koniec)],
            )
        )
    )
    roznica = pocisk.sample(czasy)[:, :3] - cel.sample(czasy)[:, :3]
    najlepszy_czas = float(czasy[0])
    najmniejsza_odleglosc = float(np.linalg.norm(roznica[0]))

    for indeks in range(len(czasy) - 1):
        zmiana = roznica[indeks + 1] - roznica[indeks]
        dlugosc_kwadrat = float(np.dot(zmiana, zmiana))
        ulamek = 0.0
        if dlugosc_kwadrat > 0:
            ulamek = float(np.clip(-np.dot(roznica[indeks], zmiana) / dlugosc_kwadrat, 0, 1))
        odleglosc = float(np.linalg.norm(roznica[indeks] + ulamek * zmiana))
        if odleglosc < najmniejsza_odleglosc:
            najmniejsza_odleglosc = odleglosc
            najlepszy_czas = float(czasy[indeks] + ulamek * (czasy[indeks + 1] - czasy[indeks]))

    return WynikTrafienia(
        najmniejsza_odleglosc <= promien_celu + promien_pocisku,
        najlepszy_czas,
        najmniejsza_odleglosc,
    )
