"""Celowanie do znanej lub przewidywanej trajektorii celu."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from strawdome.physics import G, Trajectory


@dataclass(frozen=True)
class Celowanie:
    """Rozwiązanie celowania dla jednej chwili strzału."""

    azymut: float
    kat_lufy: float
    czas_spotkania: float
    predkosc_poczatkowa: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.azymut) or not -180.0 <= self.azymut <= 180.0:
            raise ValueError("Azymut celowania musi należeć do [-180, 180] stopni.")
        if not math.isfinite(self.kat_lufy) or not 0.0 <= self.kat_lufy <= 90.0:
            raise ValueError("Kąt lufy celowania musi należeć do [0, 90] stopni.")
        if not math.isfinite(self.czas_spotkania):
            raise ValueError("Czas spotkania musi być skończony.")
        if self.predkosc_poczatkowa is not None and (
            len(self.predkosc_poczatkowa) != 3
            or not all(math.isfinite(skladowa) for skladowa in self.predkosc_poczatkowa)
        ):
            raise ValueError("Prędkość początkowa musi zawierać trzy skończone liczby.")


def wyznacz_celowanie(
    tor_celu: Trajectory,
    czas_strzalu: float,
    pozycja_dzialka: Sequence[float],
    predkosc_pocisku: float,
    czas_lotu_max: float = 30.0,
) -> Celowanie | None:
    """Znajdź najwcześniejsze balistyczne spotkanie pocisku z celem."""
    if not math.isfinite(predkosc_pocisku) or predkosc_pocisku <= 0:
        raise ValueError("Prędkość pocisku musi być skończona i dodatnia.")
    if not math.isfinite(czas_lotu_max) or czas_lotu_max <= 0:
        raise ValueError("Maksymalny czas lotu musi być skończony i dodatni.")
    if not math.isfinite(czas_strzalu):
        raise ValueError("Czas strzału musi być skończony.")
    if len(pozycja_dzialka) != 3 or not all(math.isfinite(x) for x in pozycja_dzialka):
        raise ValueError("Pozycja działka musi mieć trzy skończone współrzędne.")
    if not tor_celu.t[0] <= czas_strzalu < tor_celu.t[-1]:
        return None

    pozycja = np.asarray(pozycja_dzialka, dtype=float)
    maksymalny_czas = min(czas_lotu_max, float(tor_celu.t[-1]) - czas_strzalu)
    minimalny_czas = 0.05
    if maksymalny_czas <= minimalny_czas:
        return None

    def predkosc_potrzebna(czas_lotu: float) -> np.ndarray:
        punkt = tor_celu.sample(np.array([czas_strzalu + czas_lotu]))[0, :3]
        przesuniecie = punkt - pozycja
        przesuniecie[2] += G * czas_lotu**2 / 2
        return przesuniecie / czas_lotu

    probki = np.linspace(minimalny_czas, maksymalny_czas, 601)
    punkty = tor_celu.sample(czas_strzalu + probki)[:, :3]
    przesuniecia = punkty - pozycja
    przesuniecia[:, 2] += G * probki**2 / 2
    bledy = np.linalg.norm(przesuniecia / probki[:, None], axis=1) - predkosc_pocisku
    przejscia = np.flatnonzero(
        (bledy[:-1] == 0)
        | (bledy[1:] == 0)
        | ((bledy[:-1] < 0) & (bledy[1:] > 0))
        | ((bledy[:-1] > 0) & (bledy[1:] < 0))
    )

    for indeks in przejscia:
        lewy, prawy = float(probki[indeks]), float(probki[indeks + 1])
        blad_lewy = float(bledy[indeks])
        blad_prawy = float(bledy[indeks + 1])
        if blad_lewy == 0:
            czas_lotu = lewy
        elif blad_prawy == 0:
            czas_lotu = prawy
        else:
            for _ in range(30):
                srodek = (lewy + prawy) / 2
                blad_srodka = (
                    float(np.linalg.norm(predkosc_potrzebna(srodek))) - predkosc_pocisku
                )
                if (blad_lewy < 0) == (blad_srodka < 0):
                    lewy, blad_lewy = srodek, blad_srodka
                else:
                    prawy, blad_prawy = srodek, blad_srodka
            czas_lotu = (lewy + prawy) / 2
        vx, vy, vz = predkosc_potrzebna(czas_lotu)
        azymut = math.degrees(math.atan2(vx, vy))
        kat_lufy = math.degrees(math.atan2(vz, math.hypot(vx, vy)))
        if 0 <= kat_lufy <= 90:
            return Celowanie(azymut, kat_lufy, czas_strzalu + czas_lotu)
    return None
