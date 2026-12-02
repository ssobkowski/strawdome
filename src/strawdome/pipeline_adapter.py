"""Publiczny adapter obserwacja → moduł działka.

Pipeline pozostaje odpowiedzialny za radar, klasyfikację, EKF i predykcję.
Ten moduł zamienia jego wynik ``Track`` na neutralny kontrakt wejściowy
``PrognozaCelu`` i przygotowuje pakiet dla ``SterownikDzialka``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from strawdome.dzialko import PrognozaCelu
from strawdome.pipeline import Track
from strawdome.scenario import Scenario


@dataclass(frozen=True)
class KonfiguracjaAdapteraPredykcji:
    """Ocena ryzyka dodawana do prognoz przekazywanych działku."""

    wartosci_stref: Mapping[str, float] = field(default_factory=dict)
    domyslna_wartosc_strat: float = 1.0
    prawdopodobienstwo_przechwycenia: float = 1.0

    def __post_init__(self) -> None:
        wartosci = dict(self.wartosci_stref)
        object.__setattr__(self, "wartosci_stref", wartosci)
        if not math.isfinite(self.domyslna_wartosc_strat) or self.domyslna_wartosc_strat < 0:
            raise ValueError("Domyślna wartość strat musi być skończona i nieujemna.")
        if not math.isfinite(self.prawdopodobienstwo_przechwycenia) or not (
            0 <= self.prawdopodobienstwo_przechwycenia <= 1
        ):
            raise ValueError("Prawdopodobieństwo przechwycenia musi należeć do [0, 1].")
        if any(not isinstance(strefa, str) or not strefa.strip() for strefa in wartosci):
            raise ValueError("Nazwy stref nie mogą być puste.")
        if any(not math.isfinite(wartosc) or wartosc < 0 for wartosc in wartosci.values()):
            raise ValueError("Wartości strat muszą być skończone i nieujemne.")


@dataclass(frozen=True)
class PakietPrognoz:
    """Gotowy pakiet przekazywany do ``SterownikDzialka``."""

    czas: float
    prognozy: tuple[PrognozaCelu, ...]
    pominiete_cele: tuple[int, ...] = ()


def _poprawna_predykcja(track: Track):
    pary = zip(track.predictions, track.estimates, strict=True)
    for prediction, estymata in reversed(list(pary)):
        czasy = prediction.path.t
        if (
            len(czasy) >= 2
            and np.all(np.isfinite(czasy))
            and np.all(np.diff(czasy) > 0)
            and math.isfinite(float(estymata.t))
        ):
            return prediction, float(estymata.t)
    return None


def przygotuj_pakiet_prognoz(
    scenario: Scenario,
    tracks: Mapping[int, Track],
    *,
    konfiguracja: KonfiguracjaAdapteraPredykcji | None = None,
) -> PakietPrognoz:
    """Zamień kompletne wyniki pipeline'u na pakiet dla modułu działka.

    Funkcja nie uruchamia planisty i nie podejmuje decyzji o strzale. Jej
    jedynym zadaniem jest stabilna konwersja granicy ``Track`` → ``PrognozaCelu``.
    """
    konfiguracja = konfiguracja or KonfiguracjaAdapteraPredykcji()
    prognozy: list[PrognozaCelu] = []
    pominiete: list[int] = []
    czasy: list[float] = []
    for cel_id, track in sorted(tracks.items()):
        if cel_id != track.target_id or not track.predictions or not track.estimates:
            pominiete.append(cel_id)
            continue
        wybrane = _poprawna_predykcja(track)
        if wybrane is None:
            pominiete.append(cel_id)
            continue
        prediction, czas = wybrane
        strefa = prediction.zone
        prognozy.append(
            PrognozaCelu.z_predykcji(
                cel_id=cel_id,
                klasa=track.kind,
                predykcja=prediction,
                czas_otrzymania=czas,
                wartosc_strat=konfiguracja.wartosci_stref.get(
                    strefa or "", konfiguracja.domyslna_wartosc_strat
                ),
                prawdopodobienstwo_zagrozenia=float(strefa is not None),
                prawdopodobienstwo_przechwycenia=(
                    konfiguracja.prawdopodobienstwo_przechwycenia
                ),
                prawdopodobienstwa_klas=track.probabilities,
            )
        )
        czasy.append(czas)
    return PakietPrognoz(
        czas=max(czasy, default=0.0),
        prognozy=tuple(prognozy),
        pominiete_cele=tuple(pominiete),
    )
