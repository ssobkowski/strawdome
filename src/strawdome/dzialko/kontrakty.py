"""Kontrakty danych na granicach predyktor → planista → model fizyczny."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

from strawdome.physics import Trajectory

if TYPE_CHECKING:
    from strawdome.prediction.predictor import Prediction

type Wektor3D = tuple[float, float, float]


def _prawdopodobienstwo(wartosc: float, nazwa: str) -> None:
    if not math.isfinite(wartosc) or not 0.0 <= wartosc <= 1.0:
        raise ValueError(f"{nazwa} musi należeć do przedziału [0, 1].")


@dataclass(frozen=True)
class PrognozaCelu:
    """Dane jednego obiektu otrzymane z predyktora i klasyfikatora."""

    cel_id: int
    klasa: str
    tor: Trajectory
    czas_otrzymania: float
    strefa: str | None
    wartosc_strat: float = 1.0
    prawdopodobienstwo_zagrozenia: float = 1.0
    prawdopodobienstwo_przechwycenia: float = 1.0
    prawdopodobienstwa_klas: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.cel_id, bool) or not isinstance(self.cel_id, int):
            raise TypeError("Identyfikator celu musi być liczbą całkowitą.")
        if self.cel_id < 0:
            raise ValueError("Identyfikator celu nie może być ujemny.")
        if not self.klasa:
            raise ValueError("Klasa celu nie może być pusta.")
        if not math.isfinite(self.czas_otrzymania):
            raise ValueError("Czas otrzymania prognozy musi być skończony.")
        if not math.isfinite(self.wartosc_strat) or self.wartosc_strat < 0:
            raise ValueError("Wartość strat musi być skończona i nieujemna.")
        _prawdopodobienstwo(self.prawdopodobienstwo_zagrozenia, "Prawdopodobieństwo zagrożenia")
        _prawdopodobienstwo(
            self.prawdopodobienstwo_przechwycenia,
            "Prawdopodobieństwo przechwycenia",
        )
        for klasa, prawdopodobienstwo in self.prawdopodobienstwa_klas.items():
            if not klasa:
                raise ValueError("Nazwa klasy w rozkładzie nie może być pusta.")
            _prawdopodobienstwo(prawdopodobienstwo, f"Prawdopodobieństwo klasy {klasa}")
        suma = sum(self.prawdopodobienstwa_klas.values())
        if self.prawdopodobienstwa_klas and not math.isclose(suma, 1.0, abs_tol=1e-6):
            raise ValueError("Prawdopodobieństwa klas muszą sumować się do 1.")

    @classmethod
    def z_predykcji(
        cls,
        cel_id: int,
        klasa: str,
        predykcja: Prediction,
        czas_otrzymania: float,
        *,
        wartosc_strat: float = 1.0,
        prawdopodobienstwo_zagrozenia: float = 1.0,
        prawdopodobienstwo_przechwycenia: float = 1.0,
        prawdopodobienstwa_klas: dict[str, float] | None = None,
    ) -> PrognozaCelu:
        """Dodaj identyfikator i ocenę ryzyka do wyniku istniejącego predyktora."""
        return cls(
            cel_id=cel_id,
            klasa=klasa,
            tor=predykcja.path,
            czas_otrzymania=czas_otrzymania,
            strefa=predykcja.zone,
            wartosc_strat=wartosc_strat,
            prawdopodobienstwo_zagrozenia=prawdopodobienstwo_zagrozenia,
            prawdopodobienstwo_przechwycenia=prawdopodobienstwo_przechwycenia,
            prawdopodobienstwa_klas=dict(prawdopodobienstwa_klas or {}),
        )


@dataclass(frozen=True)
class OcenaCelu:
    """Ocena ryzyka i wykonalności widoczna dla wizualizacji."""

    cel_id: int
    klasa: str
    strefa: str | None
    oczekiwana_redukcja_strat: float
    mozna_przechwycic: bool
    planowany_czas_strzalu: float | None
    planowany_czas_przechwycenia: float | None
    powod_odrzucenia: str | None = None


@dataclass(frozen=True)
class DecyzjaPlanisty:
    """Aktualny plan kolejności neutralizacji."""

    czas: float
    dzialko_id: int
    wybrany_cel_id: int | None
    kolejnosc_celow: tuple[int, ...]
    oceny: tuple[OcenaCelu, ...]


@dataclass(frozen=True)
class KomendaStrzalu:
    """Polecenie utworzenia pocisku w modelu fizycznym."""

    strzal_id: int
    dzialko_id: int
    cel_id: int
    czas: float
    pozycja_wylotowa: Wektor3D
    predkosc_poczatkowa: Wektor3D
    azymut: float
    kat_lufy: float
    typ_pocisku: str
    przewidywany_czas_przechwycenia: float
    przewidywany_punkt_przechwycenia: Wektor3D


class StatusWynikuStrzalu(StrEnum):
    """Wynik obliczony przez model fizyczny."""

    TRAFIENIE = "hit"
    CHYBIENIE = "miss"
    ANULOWANY = "cancelled"


@dataclass(frozen=True)
class WynikStrzalu:
    """Informacja zwrotna z modelu fizycznego."""

    strzal_id: int
    cel_id: int
    czas: float
    status: StatusWynikuStrzalu
    punkt: Wektor3D | None = None

    def __post_init__(self) -> None:
        for wartosc, nazwa in (
            (self.strzal_id, "Identyfikator strzału"),
            (self.cel_id, "Identyfikator celu"),
        ):
            if isinstance(wartosc, bool) or not isinstance(wartosc, int):
                raise TypeError(f"{nazwa} musi być liczbą całkowitą.")
            if wartosc < 0:
                raise ValueError(f"{nazwa} nie może być ujemny.")
        if not math.isfinite(self.czas):
            raise ValueError("Czas wyniku musi być skończony.")
