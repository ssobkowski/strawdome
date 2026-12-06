"""Kinematyczny model pojedynczej osi obrotu.

Kąty są podawane w stopniach, prędkość w stopniach na sekundę,
a czas w sekundach.
"""

from __future__ import annotations

import math


class ModelObrotu:
    """Oś obrotu poruszająca się w kierunku zadanego kąta.

    ``okres`` włącza ruch kołowy. Dla azymutu o okresie 360° oś wybiera
    najkrótszą drogę również przy przejściu przez granicę -180°/180°.
    """

    def __init__(
        self,
        kat_poczatkowy: float = 0.0,
        predkosc_obrotu: float = 30.0,
        okres: float | None = None,
    ) -> None:
        if not math.isfinite(kat_poczatkowy):
            raise ValueError("Kąt początkowy musi być skończony.")
        if not math.isfinite(predkosc_obrotu) or predkosc_obrotu <= 0:
            raise ValueError("Prędkość obrotu musi być skończona i dodatnia.")
        if okres is not None and (not math.isfinite(okres) or okres <= 0):
            raise ValueError("Okres osi musi być skończony i dodatni albo równy None.")

        self.okres = None if okres is None else float(okres)
        self.kat = self._normalizuj(float(kat_poczatkowy))
        self.kat_zadany = self.kat
        self.predkosc_obrotu = float(predkosc_obrotu)

    def _normalizuj(self, kat: float) -> float:
        if self.okres is None:
            return kat
        return math.remainder(kat, self.okres)

    def roznica_do(self, kat: float) -> float:
        """Zwróć skierowaną, najkrótszą różnicę do wskazanego kąta."""
        roznica = float(kat) - self.kat
        if self.okres is not None:
            roznica = math.remainder(roznica, self.okres)
        return roznica

    def ustaw_kat_zadany(self, nowy_kat: float) -> None:
        """Ustaw cel ruchu osi."""
        if not math.isfinite(nowy_kat):
            raise ValueError("Kąt zadany musi być skończony.")
        self.kat_zadany = self._normalizuj(float(nowy_kat))

    def krok(self, dt: float) -> float:
        """Przesuń model w czasie o ``dt`` i zwróć aktualny kąt."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Krok czasu musi być skończony i dodatni.")

        blad = self.roznica_do(self.kat_zadany)
        maksymalna_zmiana = self.predkosc_obrotu * dt
        if abs(blad) <= maksymalna_zmiana:
            self.kat = self.kat_zadany
        else:
            self.kat = self._normalizuj(
                self.kat + math.copysign(maksymalna_zmiana, blad)
            )
        return self.kat
