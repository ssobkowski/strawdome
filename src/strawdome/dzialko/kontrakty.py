"""Kontrakty danych na granicach predyktor → planista → model fizyczny."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from numbers import Real
from typing import TYPE_CHECKING, cast

import numpy as np

from strawdome.physics import Trajectory

if TYPE_CHECKING:
    from strawdome.prediction.predictor import Prediction

type Wektor3D = tuple[float, float, float]


def _identyfikator(wartosc: int, nazwa: str) -> None:
    if isinstance(wartosc, bool) or not isinstance(wartosc, int):
        raise TypeError(f"{nazwa} musi być liczbą całkowitą.")
    if wartosc < 0:
        raise ValueError(f"{nazwa} nie może być ujemny.")


def _wektor_3d(wartosc: Iterable[object], nazwa: str) -> Wektor3D:
    try:
        elementy = tuple(wartosc)
    except TypeError as blad:
        raise TypeError(f"{nazwa} musi być sekwencją trzech liczb.") from blad
    if len(elementy) != 3 or not all(
        isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(float(x))
        for x in elementy
    ):
        raise ValueError(f"{nazwa} musi zawierać trzy skończone liczby.")
    liczby = cast(tuple[Real, Real, Real], elementy)
    return (float(liczby[0]), float(liczby[1]), float(liczby[2]))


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
    czas_do_uderzenia: float | None = None
    srodek_strefy: Wektor3D | None = None
    promien_strefy: float | None = None

    def __post_init__(self) -> None:
        _identyfikator(self.cel_id, "Identyfikator celu")
        if not isinstance(self.klasa, str) or not self.klasa.strip():
            raise ValueError("Klasa celu nie może być pusta.")
        if self.strefa is not None and (
            not isinstance(self.strefa, str) or not self.strefa.strip()
        ):
            raise ValueError("Nazwa strefy nie może być pusta.")
        if not math.isfinite(self.czas_otrzymania):
            raise ValueError("Czas otrzymania prognozy musi być skończony.")
        if (
            self.tor.t.ndim != 1
            or len(self.tor.t) < 2
            or self.tor.states.shape != (len(self.tor.t), 6)
            or not np.all(np.isfinite(self.tor.t))
            or not np.all(np.isfinite(self.tor.states))
            or np.any(np.diff(self.tor.t) <= 0)
        ):
            raise ValueError(
                "Tor celu musi zawierać co najmniej dwa poprawne stany w rosnącym czasie."
            )
        if not math.isfinite(self.wartosc_strat) or self.wartosc_strat < 0:
            raise ValueError("Wartość strat musi być skończona i nieujemna.")
        _prawdopodobienstwo(self.prawdopodobienstwo_zagrozenia, "Prawdopodobieństwo zagrożenia")
        _prawdopodobienstwo(
            self.prawdopodobienstwo_przechwycenia,
            "Prawdopodobieństwo przechwycenia",
        )
        if self.czas_do_uderzenia is not None and (
            not math.isfinite(self.czas_do_uderzenia) or self.czas_do_uderzenia < 0
        ):
            raise ValueError("Czas do uderzenia musi być skończony i nieujemny.")
        if self.srodek_strefy is not None:
            object.__setattr__(self, "srodek_strefy", _wektor_3d(self.srodek_strefy, "Środek strefy"))
        if self.promien_strefy is not None and (
            not math.isfinite(self.promien_strefy) or self.promien_strefy <= 0
        ):
            raise ValueError("Promień strefy musi być skończony i dodatni.")
        rozklad = dict(self.prawdopodobienstwa_klas)
        object.__setattr__(self, "prawdopodobienstwa_klas", rozklad)
        for klasa, prawdopodobienstwo in rozklad.items():
            if not isinstance(klasa, str) or not klasa.strip():
                raise ValueError("Nazwa klasy w rozkładzie nie może być pusta.")
            _prawdopodobienstwo(prawdopodobienstwo, f"Prawdopodobieństwo klasy {klasa}")
        suma = sum(rozklad.values())
        if rozklad and not math.isclose(suma, 1.0, abs_tol=1e-6):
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
        czas_do_uderzenia: float | None = None,
        srodek_strefy: Wektor3D | None = None,
        promien_strefy: float | None = None,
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
            czas_do_uderzenia=czas_do_uderzenia,
            srodek_strefy=srodek_strefy,
            promien_strefy=promien_strefy,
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
    ocena: float = 0.0
    czas_do_uderzenia: float | None = None
    czas_obrotu: float | None = None
    czas_lotu_pocisku: float | None = None
    odleglosc_od_srodka_strefy: float | None = None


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
    czas_lotu_pocisku: float | None = None
    wariant_toru: str = "niski"
    czas_otrzymania_prognozy: float | None = None
    przewidywany_blad_przechwycenia: float | None = None

    def __post_init__(self) -> None:
        _identyfikator(self.strzal_id, "Identyfikator strzału")
        _identyfikator(self.dzialko_id, "Identyfikator działka")
        _identyfikator(self.cel_id, "Identyfikator celu")
        if not math.isfinite(self.czas):
            raise ValueError("Czas strzału musi być skończony.")
        object.__setattr__(
            self,
            "pozycja_wylotowa",
            _wektor_3d(self.pozycja_wylotowa, "Pozycja wylotowa"),
        )
        object.__setattr__(
            self,
            "predkosc_poczatkowa",
            _wektor_3d(self.predkosc_poczatkowa, "Prędkość początkowa"),
        )
        if not math.isfinite(self.azymut) or not -180.0 <= self.azymut <= 180.0:
            raise ValueError("Azymut strzału musi należeć do [-180, 180] stopni.")
        if not math.isfinite(self.kat_lufy) or not 0.0 <= self.kat_lufy <= 90.0:
            raise ValueError("Kąt lufy musi należeć do [0, 90] stopni.")
        if not isinstance(self.typ_pocisku, str) or not self.typ_pocisku.strip():
            raise ValueError("Typ pocisku nie może być pusty.")
        if (
            not math.isfinite(self.przewidywany_czas_przechwycenia)
            or self.przewidywany_czas_przechwycenia < self.czas
        ):
            raise ValueError("Przewidywany czas przechwycenia nie może poprzedzać strzału.")
        if self.czas_lotu_pocisku is not None and (
            not math.isfinite(self.czas_lotu_pocisku) or self.czas_lotu_pocisku < 0
        ):
            raise ValueError("Czas lotu pocisku musi być skończony i nieujemny.")
        if self.czas_otrzymania_prognozy is not None and not math.isfinite(
            self.czas_otrzymania_prognozy
        ):
            raise ValueError("Czas otrzymania prognozy musi być skończony.")
        if self.przewidywany_blad_przechwycenia is not None and (
            not math.isfinite(self.przewidywany_blad_przechwycenia)
            or self.przewidywany_blad_przechwycenia < 0
        ):
            raise ValueError("Przewidywany błąd przechwycenia musi być skończony i nieujemny.")
        if self.wariant_toru not in ("niski", "wysoki"):
            raise ValueError("Wariant toru musi być równy 'niski' albo 'wysoki'.")
        object.__setattr__(
            self,
            "przewidywany_punkt_przechwycenia",
            _wektor_3d(
                self.przewidywany_punkt_przechwycenia,
                "Przewidywany punkt przechwycenia",
            ),
        )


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
        _identyfikator(self.strzal_id, "Identyfikator strzału")
        _identyfikator(self.cel_id, "Identyfikator celu")
        if not math.isfinite(self.czas):
            raise ValueError("Czas wyniku musi być skończony.")
        try:
            status = StatusWynikuStrzalu(self.status)
        except (TypeError, ValueError) as blad:
            raise ValueError(f"Nieznany status wyniku strzału: {self.status!r}.") from blad
        object.__setattr__(self, "status", status)
        if self.punkt is not None:
            object.__setattr__(self, "punkt", _wektor_3d(self.punkt, "Punkt wyniku"))
