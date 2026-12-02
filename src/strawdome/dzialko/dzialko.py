"""Dwie osie obrotu, amunicja i przeładowanie działka.

Kąty są podawane w stopniach, czas w sekundach, a pozycje w metrach.
Azymut 0° wskazuje północ (+y), a 90° wschód (+x).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from .model_obrotu import ModelObrotu

type Pozycja3D = tuple[float, float, float]


class StatusDzialka(StrEnum):
    """Stan widoczny dla modelu fizycznego i wizualizacji."""

    BEZCZYNNY = "idle"
    OBRACANIE = "rotating"
    GOTOWE = "ready"
    OCZEKIWANIE = "cooldown"
    PRZELADOWANIE = "reloading"


@dataclass(frozen=True)
class StanDzialka:
    """Niemutowalny zapis bieżącego stanu działka."""

    czas: float
    pozycja: Pozycja3D
    azymut: float
    kat_lufy: float
    azymut_zadany: float
    kat_lufy_zadany: float
    amunicja: int
    czas_do_gotowosci: float
    gotowe: bool
    dzialko_id: int
    cel_id: int | None
    status: StatusDzialka


@dataclass(frozen=True)
class Strzal:
    """Parametry działka w chwili oddania strzału."""

    czas: float
    cel_id: int
    pozycja: Pozycja3D
    azymut: float
    kat_lufy: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.czas):
            raise ValueError("Czas strzału musi być skończony.")
        if isinstance(self.cel_id, bool) or not isinstance(self.cel_id, int):
            raise TypeError("Identyfikator celu musi być liczbą całkowitą.")
        if self.cel_id < 0:
            raise ValueError("Identyfikator celu nie może być ujemny.")
        object.__setattr__(self, "pozycja", _pozycja_3d(self.pozycja, "Pozycja strzału"))
        if not math.isfinite(self.azymut) or not -180.0 <= self.azymut <= 180.0:
            raise ValueError("Azymut strzału musi należeć do [-180, 180] stopni.")
        if not math.isfinite(self.kat_lufy) or not 0.0 <= self.kat_lufy <= 90.0:
            raise ValueError("Kąt lufy musi należeć do [0, 90] stopni.")


def _pozycja_3d(wartosci: Sequence[float], nazwa: str) -> Pozycja3D:
    if len(wartosci) != 3 or not all(math.isfinite(x) for x in wartosci):
        raise ValueError(f"{nazwa} musi zawierać trzy skończone współrzędne.")
    return (float(wartosci[0]), float(wartosci[1]), float(wartosci[2]))


class Dzialko:
    """Uproszczony stan mechaniczny działka."""

    def __init__(
        self,
        pozycja: Sequence[float] = (0.0, 0.0, 0.0),
        pojemnosc_magazynka: int = 2,
        predkosc_azymutu: float = 30.0,
        predkosc_kata_lufy: float = 20.0,
        odstep_miedzy_strzalami: float = 2.0,
        czas_przeladowania: float = 5.0,
        dzialko_id: int = 0,
    ) -> None:
        self.pozycja = _pozycja_3d(pozycja, "Pozycja")
        if isinstance(pojemnosc_magazynka, bool) or not isinstance(pojemnosc_magazynka, int):
            raise TypeError("Pojemność magazynka musi być dodatnią liczbą całkowitą.")
        if pojemnosc_magazynka <= 0:
            raise ValueError("Pojemność magazynka musi być dodatnią liczbą całkowitą.")
        for wartosc in (predkosc_azymutu, predkosc_kata_lufy):
            if not math.isfinite(wartosc) or wartosc <= 0:
                raise ValueError("Prędkości obrotu muszą być skończone i dodatnie.")
        for wartosc in (odstep_miedzy_strzalami, czas_przeladowania):
            if not math.isfinite(wartosc) or wartosc < 0:
                raise ValueError("Czasy muszą być skończone i nieujemne.")
        if isinstance(dzialko_id, bool) or not isinstance(dzialko_id, int):
            raise TypeError("Identyfikator działka musi być liczbą całkowitą.")
        if dzialko_id < 0:
            raise ValueError("Identyfikator działka nie może być ujemny.")

        self.dzialko_id = dzialko_id
        self.azymut = ModelObrotu(predkosc_obrotu=predkosc_azymutu, okres=360.0)
        self.kat_lufy = ModelObrotu(predkosc_obrotu=predkosc_kata_lufy)
        self.pojemnosc_magazynka = pojemnosc_magazynka
        self.amunicja = pojemnosc_magazynka
        self.odstep_miedzy_strzalami = float(odstep_miedzy_strzalami)
        self.czas_przeladowania = float(czas_przeladowania)
        self.czas = 0.0
        self.nastepny_strzal = 0.0
        self.koniec_przeladowania: float | None = None
        self.cel_id: int | None = None

    def ustaw_katy(self, azymut: float, kat_lufy: float) -> None:
        """Ustaw docelowy azymut i kąt podniesienia lufy."""
        if not math.isfinite(azymut) or not -180.0 <= azymut <= 180.0:
            raise ValueError("Azymut musi należeć do przedziału od -180° do 180°.")
        if not math.isfinite(kat_lufy) or not 0.0 <= kat_lufy <= 90.0:
            raise ValueError("Kąt podniesienia lufy musi należeć do przedziału od 0° do 90°.")
        self.azymut.ustaw_kat_zadany(azymut)
        self.kat_lufy.ustaw_kat_zadany(kat_lufy)

    def ustaw_cel(self, cel_id: int, azymut: float, kat_lufy: float) -> None:
        """Przypisz cel i rozpocznij obrót w kierunku rozwiązania celowania."""
        if isinstance(cel_id, bool) or not isinstance(cel_id, int):
            raise TypeError("Identyfikator celu musi być liczbą całkowitą.")
        if cel_id < 0:
            raise ValueError("Identyfikator celu nie może być ujemny.")
        self.ustaw_katy(azymut, kat_lufy)
        self.cel_id = cel_id

    def anuluj_cel(self) -> None:
        """Usuń przypisanie celu bez zmiany aktualnego ustawienia osi."""
        self.cel_id = None
        self.ustaw_katy(self.azymut.kat, self.kat_lufy.kat)

    def ustaw_cel_na_punkt(self, punkt: Sequence[float]) -> None:
        """Przelicz punkt w przestrzeni na docelowe kąty działka."""
        x, y, z = _pozycja_3d(punkt, "Punkt celu")
        dx = x - self.pozycja[0]
        dy = y - self.pozycja[1]
        dz = z - self.pozycja[2]
        if dz < 0 or (dx == 0 and dy == 0 and dz == 0):
            raise ValueError("Cel musi znajdować się nad działkiem i poza jego pozycją.")
        self.ustaw_katy(
            math.degrees(math.atan2(dx, dy)),
            math.degrees(math.atan2(dz, math.hypot(dx, dy))),
        )

    def krok(self, dt: float) -> None:
        """Zaktualizuj obrót, zegar i stan przeładowania."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Krok czasu musi być skończony i dodatni.")
        self.azymut.krok(dt)
        self.kat_lufy.krok(dt)
        self.czas += dt
        if self.koniec_przeladowania is not None and self.czas >= self.koniec_przeladowania:
            self.amunicja = self.pojemnosc_magazynka
            self.koniec_przeladowania = None

    def cel_osiagniety(self) -> bool:
        """Sprawdź, czy obie osie osiągnęły zadane kąty."""
        return (
            self.azymut.kat == self.azymut.kat_zadany
            and self.kat_lufy.kat == self.kat_lufy.kat_zadany
        )

    def moze_strzelic(self) -> bool:
        """Sprawdź gotowość mechaniczną i stan amunicji."""
        return (
            self.cel_osiagniety()
            and self.amunicja > 0
            and self.koniec_przeladowania is None
            and self.czas >= self.nastepny_strzal
        )

    def czas_obrotu_do(self, azymut: float, kat_lufy: float) -> float:
        """Zwróć czas potrzebny do osiągnięcia wskazanych kątów."""
        if not math.isfinite(azymut) or not -180.0 <= azymut <= 180.0:
            raise ValueError("Azymut musi należeć do przedziału od -180° do 180°.")
        if not math.isfinite(kat_lufy) or not 0.0 <= kat_lufy <= 90.0:
            raise ValueError("Kąt podniesienia lufy musi należeć do przedziału od 0° do 90°.")
        return max(
            abs(self.azymut.roznica_do(azymut)) / self.azymut.predkosc_obrotu,
            abs(kat_lufy - self.kat_lufy.kat) / self.kat_lufy.predkosc_obrotu,
        )

    def czas_do_odblokowania(self) -> float:
        """Zwróć czas blokady wynikającej z odstępu lub przeładowania."""
        czas_odstepu = max(0.0, self.nastepny_strzal - self.czas)
        czas_przeladowania = (
            0.0
            if self.koniec_przeladowania is None
            else max(0.0, self.koniec_przeladowania - self.czas)
        )
        return max(czas_odstepu, czas_przeladowania)

    def status(self) -> StatusDzialka:
        """Wyznacz bieżący stan automatu działka."""
        if self.koniec_przeladowania is not None:
            return StatusDzialka.PRZELADOWANIE
        if not self.cel_osiagniety():
            return StatusDzialka.OBRACANIE
        if self.czas < self.nastepny_strzal:
            return StatusDzialka.OCZEKIWANIE
        if self.cel_id is None:
            return StatusDzialka.BEZCZYNNY
        return StatusDzialka.GOTOWE

    def stan(self) -> StanDzialka:
        """Zwróć bieżący stan oraz czas pozostały do gotowości."""
        czas_obrotu = max(
            abs(self.azymut.roznica_do(self.azymut.kat_zadany))
            / self.azymut.predkosc_obrotu,
            abs(self.kat_lufy.kat_zadany - self.kat_lufy.kat) / self.kat_lufy.predkosc_obrotu,
        )
        czas_blokady = self.czas_do_odblokowania()
        return StanDzialka(
            czas=self.czas,
            pozycja=self.pozycja,
            azymut=self.azymut.kat,
            kat_lufy=self.kat_lufy.kat,
            azymut_zadany=self.azymut.kat_zadany,
            kat_lufy_zadany=self.kat_lufy.kat_zadany,
            amunicja=self.amunicja,
            czas_do_gotowosci=max(czas_obrotu, czas_blokady),
            gotowe=self.moze_strzelic(),
            dzialko_id=self.dzialko_id,
            cel_id=self.cel_id,
            status=self.status(),
        )

    def strzel(self) -> bool:
        """Oddaj strzał, jeśli działko jest gotowe."""
        if not self.moze_strzelic():
            return False
        self.amunicja -= 1
        self.nastepny_strzal = self.czas + self.odstep_miedzy_strzalami
        if self.amunicja == 0:
            if self.czas_przeladowania == 0:
                self.amunicja = self.pojemnosc_magazynka
            else:
                self.koniec_przeladowania = self.czas + self.czas_przeladowania
        return True

    def strzel_do(self, cel_id: int) -> Strzal | None:
        """Oddaj strzał i zwróć jego parametry albo ``None``."""
        if isinstance(cel_id, bool) or not isinstance(cel_id, int):
            raise TypeError("Identyfikator celu musi być liczbą całkowitą.")
        if cel_id < 0:
            raise ValueError("Identyfikator celu nie może być ujemny.")
        if self.cel_id is not None and self.cel_id != cel_id:
            raise ValueError("Nie można przypisać strzału do innego celu niż aktualnie ustawiony.")
        if not self.strzel():
            return None
        self.cel_id = cel_id
        return Strzal(self.czas, cel_id, self.pozycja, self.azymut.kat, self.kat_lufy.kat)
