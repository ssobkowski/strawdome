"""Neutralny kontrakt modelu własnego pocisku.

Moduł działka opisuje wykonalność przechwycenia na podstawie tego kontraktu.
Model fizyczny nie wybiera celu i nie podejmuje decyzji taktycznych.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

try:
    from scipy.optimize import least_squares
except ImportError:  # scipy jest zależnością pośrednią, ale nie blokuje prostych testów modułu
    least_squares = None

from strawdome.physics import Phase, Trajectory, simulate_phases
from strawdome.threats import Mortar

from .celowanie import Celowanie

_MINIMALNY_CZAS_OPTYMALIZACJI = 0.08


class ModelPocisku(Protocol):
    """Minimalne dane potrzebne solverowi celowania."""

    @property
    def typ(self) -> str: ...

    @property
    def predkosc_wylotowa(self) -> float: ...

    @property
    def czas_lotu_max(self) -> float: ...

class ModelPociskuZSolverem(ModelPocisku, Protocol):
    """Rozszerzony kontrakt dla modelu z własną propagacją i solverem."""

    def wyznacz_celowanie(
        self,
        tor_celu: Trajectory,
        czas_strzalu: float,
        pozycja_dzialka: Sequence[float],
        czas_lotu_max: float,
    ) -> Celowanie | None: ...


@dataclass(frozen=True)
class KonfiguracjaMortara:
    """Parametry interceptora odpowiadające ``World.InterceptorConfig``."""

    masa: float = 1.0
    srednica: float = 0.03
    cd: float = 0.25
    promien_przechwycenia: float = 30.0
    czas_lotu_max: float = 60.0
    wiatr: tuple[float, float, float] = (0.0, 0.0, 0.0)
    dt: float = 0.05
    solver_dt: float = 0.25

    def __post_init__(self) -> None:
        for value, name in (
            (self.masa, "Masa"),
            (self.srednica, "Średnica"),
            (self.czas_lotu_max, "Maksymalny czas lotu"),
            (self.dt, "Krok czasu"),
            (self.solver_dt, "Krok czasu solvera"),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} musi być skończona i dodatnia.")
        if not math.isfinite(self.cd) or self.cd < 0:
            raise ValueError("Cd musi być skończone i nieujemne.")
        if not math.isfinite(self.promien_przechwycenia) or self.promien_przechwycenia < 0:
            raise ValueError("Promień przechwycenia musi być skończony i nieujemny.")
        if len(self.wiatr) != 3 or not all(math.isfinite(float(x)) for x in self.wiatr):
            raise ValueError("Wiatr musi zawierać trzy skończone liczby.")


@dataclass(frozen=True)
class DiagnostykaSolvera:
    """Wynik diagnostyczny ostatniego wyszukiwania rozwiązania."""

    powod: str
    najlepszy_blad: float | None = None
    najlepszy_czas_lotu: float | None = None
    najlepszy_azymut: float | None = None
    najlepszy_kat_lufy: float | None = None
    liczba_kandydatow: int = 0
    czas_obliczen: float = 0.0


@dataclass(frozen=True)
class ModelMortarPocisku:
    """Numeryczny model interceptora zgodny z ``World.spawn_interceptor``."""

    predkosc_wylotowa: float
    konfiguracja: KonfiguracjaMortara = KonfiguracjaMortara()
    typ: str = "interceptor"
    preferencja_toru: str = "niski"
    maksymalny_blad: float | None = None
    ostatni_powod: str | None = None
    ostatnia_diagnostyka: DiagnostykaSolvera | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.predkosc_wylotowa) or self.predkosc_wylotowa <= 0:
            raise ValueError("Prędkość wylotowa musi być skończona i dodatnia.")
        if not isinstance(self.typ, str) or not self.typ.strip():
            raise ValueError("Typ pocisku nie może być pusty.")
        if self.preferencja_toru not in ("niski", "wysoki", "automatyczny"):
            raise ValueError("Nieznana preferencja toru.")
        if self.maksymalny_blad is not None and (
            not math.isfinite(self.maksymalny_blad) or self.maksymalny_blad < 0
        ):
            raise ValueError("Maksymalny błąd musi być skończony i nieujemny.")

    @property
    def czas_lotu_max(self) -> float:
        return self.konfiguracja.czas_lotu_max

    @property
    def wiatr(self) -> tuple[float, float, float]:
        return self.konfiguracja.wiatr

    def _pocisk(
        self,
        czas_strzalu: float,
        pozycja: Sequence[float],
        azymut: float,
        kat_lufy: float,
    ) -> Mortar:
        return Mortar(
            kind=self.typ,
            launch_point=np.asarray(pozycja, dtype=float),
            launch_time=czas_strzalu,
            heading=azymut,
            elevation=kat_lufy,
            launch_speed=self.predkosc_wylotowa,
            mass=self.konfiguracja.masa,
            diameter=self.konfiguracja.srednica,
            cd=self.konfiguracja.cd,
            wind=np.asarray(self.konfiguracja.wiatr, dtype=float),
            t_max=self.konfiguracja.czas_lotu_max,
            dt=self.konfiguracja.dt,
        )

    def propaguj(
        self,
        czas_strzalu: float,
        pozycja: Sequence[float],
        azymut: float,
        kat_lufy: float,
        czas_lotu: float,
        krok_czasu: float | None = None,
    ) -> Trajectory:
        """Propaguj pocisk tym samym akcelerometrem co ``Mortar`` w ``World``."""
        if not math.isfinite(czas_lotu) or czas_lotu <= 0:
            raise ValueError("Czas lotu musi być skończony i dodatni.")
        mortar = self._pocisk(czas_strzalu, pozycja, azymut, kat_lufy)
        return simulate_phases(
            [Phase(czas_lotu, mortar.coast_acceleration)],
            mortar.initial_state(),
            t0=czas_strzalu,
            dt=min(krok_czasu or self.konfiguracja.dt, czas_lotu),
        )

    def wyznacz_celowanie(
        self,
        tor_celu: Trajectory,
        czas_strzalu: float,
        pozycja_dzialka: Sequence[float],
        czas_lotu_max: float,
    ) -> Celowanie | None:
        from .celowanie import wyznacz_celowanie

        poczatek = time.perf_counter()
        object.__setattr__(self, "ostatni_powod", None)
        object.__setattr__(self, "ostatnia_diagnostyka", None)
        if not tor_celu.t[0] <= czas_strzalu < tor_celu.t[-1]:
            self._ustaw_diagnostyke("czas strzału poza trajektorią celu", poczatek)
            return None
        maksymalny_czas = min(czas_lotu_max, self.czas_lotu_max, float(tor_celu.t[-1]) - czas_strzalu)
        minimalny_czas = _MINIMALNY_CZAS_OPTYMALIZACJI if least_squares is not None else 0.05
        if maksymalny_czas <= minimalny_czas:
            self._ustaw_diagnostyke("brak czasu na przechwycenie", poczatek)
            return None

        preferencje = (
            ("niski", "wysoki") if self.preferencja_toru == "automatyczny" else (self.preferencja_toru,)
        )
        kandydaci: list[Celowanie] = []
        najlepsza_diagnostyka: DiagnostykaSolvera | None = None
        odrzucono_przedwczesny_lot = False
        for preferencja in preferencje:
            przyblizenie = wyznacz_celowanie(
                tor_celu,
                czas_strzalu,
                pozycja_dzialka,
                self.predkosc_wylotowa,
                maksymalny_czas,
                preferencja,
                self.konfiguracja.wiatr,
            )
            czasy = []
            if przyblizenie is not None:
                czasy.append(float(przyblizenie.czas_spotkania - czas_strzalu))
            pierwszy_czas = max(_MINIMALNY_CZAS_OPTYMALIZACJI, min(0.5, maksymalny_czas * 0.05))
            czasy.extend(np.linspace(pierwszy_czas, maksymalny_czas, 5).tolist())
            if przyblizenie is None:
                heading = math.atan2(
                    tor_celu.impact_point[0] - pozycja_dzialka[0],
                    tor_celu.impact_point[1] - pozycja_dzialka[1],
                )
                elevation = math.atan2(
                    tor_celu.impact_point[2] - pozycja_dzialka[2],
                    math.hypot(
                        tor_celu.impact_point[0] - pozycja_dzialka[0],
                        tor_celu.impact_point[1] - pozycja_dzialka[1],
                    ),
                )
            else:
                velocity = np.asarray(przyblizenie.predkosc_poczatkowa)
                heading = math.atan2(float(velocity[0]), float(velocity[1]))
                elevation = math.atan2(float(velocity[2]), math.hypot(float(velocity[0]), float(velocity[1])))

            najlepszy: tuple[float, float, float, float] | None = None
            for czas_lotu in sorted(set(float(x) for x in czasy if 0.05 < x <= maksymalny_czas)):
                wynik = self._optymalizuj_parametry(
                    tor_celu,
                    czas_strzalu,
                    pozycja_dzialka,
                    czas_lotu,
                    heading,
                    elevation,
                    preferencja,
                    maksymalny_czas,
                )
                if wynik is None:
                    continue
                blad, heading_wynik, elevation_wynik, czas_lotu_wynik = wynik
                if najlepszy is None or blad < najlepszy[0]:
                    najlepszy = (blad, heading_wynik, elevation_wynik, czas_lotu_wynik)
            if najlepszy is None:
                continue
            blad, heading_wynik, elevation_wynik, czas_lotu = najlepszy
            potwierdzona = self.propaguj(
                czas_strzalu,
                pozycja_dzialka,
                heading_wynik,
                elevation_wynik,
                czas_lotu,
            )
            planowany_czas = czas_strzalu + czas_lotu
            if potwierdzona.t[-1] < planowany_czas - 1e-7:
                odrzucono_przedwczesny_lot = True
                object.__setattr__(
                    self,
                    "ostatni_powod",
                    "pocisk zakończył lot przed planowanym czasem przechwycenia",
                )
                continue
            cel = tor_celu.sample(np.array([planowany_czas]))[0, :3]
            blad = float(np.linalg.norm(potwierdzona.states[-1, :3] - cel))
            diagnostyka = DiagnostykaSolvera(
                powod="kandydat znaleziony",
                najlepszy_blad=blad,
                najlepszy_czas_lotu=czas_lotu,
                najlepszy_azymut=math.degrees(heading_wynik),
                najlepszy_kat_lufy=math.degrees(elevation_wynik),
                liczba_kandydatow=len(czasy),
                czas_obliczen=time.perf_counter() - poczatek,
            )
            if najlepsza_diagnostyka is None or blad < (najlepsza_diagnostyka.najlepszy_blad or math.inf):
                najlepsza_diagnostyka = diagnostyka
            if self.maksymalny_blad is None:
                limit = self.konfiguracja.promien_przechwycenia
            else:
                limit = self.maksymalny_blad
            if blad > limit:
                object.__setattr__(self, "ostatni_powod", f"błąd przechwycenia {blad:.2f} m > {limit:.2f} m")
                continue
            kandydaci.append(
                Celowanie(
                    math.degrees(heading_wynik),
                    math.degrees(elevation_wynik),
                    czas_strzalu + czas_lotu,
                    tuple(
                        float(x)
                        for x in self.predkosc_wylotowa
                        * np.array(
                            [
                                math.cos(elevation_wynik) * math.sin(heading_wynik),
                                math.cos(elevation_wynik) * math.cos(heading_wynik),
                                math.sin(elevation_wynik),
                            ]
                        )
                    ),
                    "niski" if elevation_wynik <= math.radians(45.0) else "wysoki",
                    blad,
                )
            )
        if not kandydaci:
            if najlepsza_diagnostyka is not None:
                self._ustaw_diagnostyke(
                    f"najlepszy błąd przechwycenia {najlepsza_diagnostyka.najlepszy_blad:.2f} m > "
                    f"{(self.maksymalny_blad if self.maksymalny_blad is not None else self.konfiguracja.promien_przechwycenia):.2f} m",
                    poczatek,
                    najlepsza_diagnostyka,
                )
            else:
                self._ustaw_diagnostyke(
                    "pocisk zakończył lot przed planowanym czasem przechwycenia"
                    if odrzucono_przedwczesny_lot
                    else "brak rozwiązania w przeszukanym zakresie",
                    poczatek,
                )
            return None
        if self.preferencja_toru == "wysoki":
            return max(kandydaci, key=lambda x: x.kat_lufy)
        if self.preferencja_toru == "automatyczny":
            return min(kandydaci, key=lambda x: (x.blad_przechwycenia, x.czas_spotkania))
        return min(kandydaci, key=lambda x: x.czas_spotkania)

    def _ustaw_diagnostyke(
        self,
        powod: str,
        poczatek: float,
        diagnostyka: DiagnostykaSolvera | None = None,
    ) -> None:
        if diagnostyka is None:
            diagnostyka = DiagnostykaSolvera(powod=powod, czas_obliczen=time.perf_counter() - poczatek)
        else:
            diagnostyka = DiagnostykaSolvera(
                powod=powod,
                najlepszy_blad=diagnostyka.najlepszy_blad,
                najlepszy_czas_lotu=diagnostyka.najlepszy_czas_lotu,
                najlepszy_azymut=diagnostyka.najlepszy_azymut,
                najlepszy_kat_lufy=diagnostyka.najlepszy_kat_lufy,
                liczba_kandydatow=diagnostyka.liczba_kandydatow,
                czas_obliczen=time.perf_counter() - poczatek,
            )
        object.__setattr__(self, "ostatni_powod", powod)
        object.__setattr__(self, "ostatnia_diagnostyka", diagnostyka)

    def _optymalizuj_parametry(
        self,
        tor_celu: Trajectory,
        czas_strzalu: float,
        pozycja_dzialka: Sequence[float],
        czas_lotu: float,
        heading: float,
        elevation: float,
        preferencja: str,
        maksymalny_czas: float,
    ) -> tuple[float, float, float, float] | None:
        """Wspólnie dopasuj czas lotu i kąty do punktu celu."""
        if least_squares is None:
            wynik = self._optymalizuj_katy(tor_celu, czas_strzalu, pozycja_dzialka, czas_lotu, heading, elevation)
            return None if wynik is None else (*wynik, czas_lotu)

        if preferencja == "niski":
            min_e, max_e = 0.01, math.radians(44.9)
            starty_e = (math.radians(15), math.radians(35))
        else:
            min_e, max_e = math.radians(45.1), math.radians(89.0)
            starty_e = (math.radians(55), math.radians(75))

        def blad_wektor(parametry: Sequence[float]) -> np.ndarray:
            h, e, t_lotu = map(float, parametry)
            cel = tor_celu.sample(np.array([czas_strzalu + t_lotu]))[0, :3]
            tor = self.propaguj(czas_strzalu, pozycja_dzialka, h, e, t_lotu, krok_czasu=self.konfiguracja.solver_dt)
            if tor.t[-1] < czas_strzalu + t_lotu - 1e-7:
                return np.full(3, 1e12)
            return np.asarray(tor.states[-1, :3] - cel, dtype=float)

        najlepszy: tuple[float, float, float, float] | None = None
        for start_e in starty_e:
            start_t = np.clip(czas_lotu, _MINIMALNY_CZAS_OPTYMALIZACJI, maksymalny_czas)
            start = np.array([heading, start_e, start_t])
            resultaat = least_squares(
                blad_wektor,
                x0=start,
                bounds=(
                    np.array([-2.0 * math.pi, min_e, _MINIMALNY_CZAS_OPTYMALIZACJI]),
                    np.array([2.0 * math.pi, max_e, maksymalny_czas]),
                ),
                max_nfev=10,
                xtol=2e-4,
                ftol=2e-4,
                gtol=2e-4,
            )
            blad = float(np.linalg.norm(blad_wektor(resultaat.x)))
            kandydat = (blad, math.remainder(float(resultaat.x[0]), 2.0 * math.pi), float(resultaat.x[1]), float(resultaat.x[2]))
            if najlepszy is None or kandydat[0] < najlepszy[0]:
                najlepszy = kandydat
        return najlepszy

    def _optymalizuj_katy(
        self,
        tor_celu: Trajectory,
        czas_strzalu: float,
        pozycja_dzialka: Sequence[float],
        czas_lotu: float,
        heading: float,
        elevation: float,
    ) -> tuple[float, float, float] | None:
        if not 0.0 <= elevation <= math.pi / 2:
            elevation = float(np.clip(elevation, 0.01, math.pi / 2 - 0.01))
        cel = tor_celu.sample(np.array([czas_strzalu + czas_lotu]))[0, :3]

        def blad_wektor(katy: Sequence[float]) -> np.ndarray:
            h, e = float(katy[0]), float(katy[1])
            traj = self.propaguj(
                czas_strzalu,
                pozycja_dzialka,
                h,
                e,
                czas_lotu,
                krok_czasu=self.konfiguracja.solver_dt,
            )
            if traj.t[-1] < czas_strzalu + czas_lotu - 1e-7:
                return np.full(3, 1e12)
            return np.asarray(traj.states[-1, :3] - cel, dtype=float)

        if least_squares is None:
            najlepszy = (float(np.linalg.norm(blad_wektor((heading, elevation)))), heading, elevation)
            for krok in (math.radians(8.0), math.radians(2.0)):
                for dh, de in ((-krok, 0.0), (krok, 0.0), (0.0, -krok), (0.0, krok)):
                    h = math.remainder(najlepszy[1] + dh, 2.0 * math.pi)
                    e = float(np.clip(najlepszy[2] + de, 0.0, math.pi / 2))
                    kandydat = (float(np.linalg.norm(blad_wektor((h, e)))), h, e)
                    if kandydat[0] < najlepszy[0]:
                        najlepszy = kandydat
            return najlepszy if math.isfinite(najlepszy[0]) else None

        starty = [
            (heading, elevation),
            (heading, float(np.clip(math.pi / 4, 0.0, math.pi / 2))),
            (heading, float(np.clip(math.pi / 6, 0.0, math.pi / 2))),
        ]
        najlepszy: tuple[float, float, float] | None = None
        for start_h, start_e in starty:
            wynik = least_squares(
                blad_wektor,
                x0=np.array([start_h, start_e], dtype=float),
                bounds=(np.array([-2.0 * math.pi, 0.0]), np.array([2.0 * math.pi, math.pi / 2])),
                max_nfev=24,
                xtol=1e-4,
                ftol=1e-4,
                gtol=1e-4,
            )
            blad = float(np.linalg.norm(blad_wektor(wynik.x)))
            kandydat = (blad, math.remainder(float(wynik.x[0]), 2.0 * math.pi), float(wynik.x[1]))
            if najlepszy is None or kandydat[0] < najlepszy[0]:
                najlepszy = kandydat
        return najlepszy if najlepszy is not None and math.isfinite(najlepszy[0]) else None


@dataclass(frozen=True)
class UproszczonyModelPocisku:
    """Testowa balistyka: stała prędkość i grawitacja."""

    predkosc_wylotowa: float = 500.0
    czas_lotu_max: float = 30.0
    typ: str = "interceptor"
    wiatr: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if not math.isfinite(self.predkosc_wylotowa) or self.predkosc_wylotowa <= 0:
            raise ValueError("Prędkość wylotowa musi być skończona i dodatnia.")
        if not math.isfinite(self.czas_lotu_max) or self.czas_lotu_max <= 0:
            raise ValueError("Maksymalny czas lotu musi być skończony i dodatni.")
        if not isinstance(self.typ, str) or not self.typ.strip():
            raise ValueError("Typ pocisku nie może być pusty.")
        if len(self.wiatr) != 3 or not all(math.isfinite(float(x)) for x in self.wiatr):
            raise ValueError("Wiatr musi zawierać trzy skończone liczby.")
