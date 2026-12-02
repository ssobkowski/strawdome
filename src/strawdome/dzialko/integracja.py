"""Przyczynowe połączenie radaru, klasyfikacji, predykcji i działka.

Moduł nie zna wewnętrznej implementacji wizualizacji ani docelowego modelu
fizycznego. Na wejściu przyjmuje kolejne skany radaru i wyniki strzałów, a na
wyjściu wystawia stan działka, decyzję planisty oraz komendy strzału.
"""

from __future__ import annotations

import heapq
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from strawdome.classification.classifier import extract_features
from strawdome.prediction.ekf import EkfConfig, EkfEstimate, motion_for_kind, track_ekf
from strawdome.prediction.predictor import Prediction, predict
from strawdome.radar import Measurement, RadarConfig, RadarScan, scan_scenario
from strawdome.scenario import ProtectedZone, Scenario

from .balistyka import ModelPocisku
from .dzialko import Dzialko, StanDzialka, Strzal
from .kontrakty import (
    DecyzjaPlanisty,
    KomendaStrzalu,
    PrognozaCelu,
    StatusWynikuStrzalu,
    WynikStrzalu,
)
from .planista import KonfiguracjaPlanisty, PlanistaObrony
from .sterownik import SterownikDzialka
from .symulacja_strzalu import ParametryPocisku, lot_pocisku, sprawdz_trafienie


class ModelKlasyfikacji(Protocol):
    """Interfejs klasyfikatora używany wyłącznie przez moduł działka."""

    classes_: Any

    def predict_proba(self, features: Any, /) -> Any: ...


def _klasyfikuj(
    model: ModelKlasyfikacji, pomiary: list[Measurement]
) -> dict[str, float]:
    klasy = tuple(str(klasa) for klasa in model.classes_)
    prawdopodobienstwa = np.asarray(
        model.predict_proba([extract_features(pomiary)])[0], dtype=float
    )
    if (
        not klasy
        or len(klasy) != len(set(klasy))
        or any(not klasa.strip() for klasa in klasy)
        or prawdopodobienstwa.shape != (len(klasy),)
    ):
        raise ValueError("Klasyfikator zwrócił niezgodną liczbę klas i prawdopodobieństw.")
    if not np.all(np.isfinite(prawdopodobienstwa)) or np.any(prawdopodobienstwa < 0):
        raise ValueError("Klasyfikator zwrócił nieprawidłowe prawdopodobieństwa.")
    if not math.isclose(float(prawdopodobienstwa.sum()), 1.0, abs_tol=1e-6):
        raise ValueError("Prawdopodobieństwa klasyfikatora muszą sumować się do 1.")
    return {
        str(klasa): float(prawdopodobienstwo)
        for klasa, prawdopodobienstwo in zip(
            klasy, prawdopodobienstwa, strict=True
        )
    }


@dataclass(frozen=True)
class KonfiguracjaIntegracji:
    """Reguły aktualizowania śledzeń i mapowania ryzyka na planistę."""

    minimalna_liczba_pomiarow: int = 3
    okno_klasyfikacji: float = 10.0
    okno_ekf: float = 30.0
    okres_aktualizacji_predykcji: float = 1.0
    timeout_sledzenia: float = 2.0
    wartosci_stref: dict[str, float] = field(default_factory=dict)
    domyslna_wartosc_strefy: float = 1.0
    prawdopodobienstwo_przechwycenia: float = 1.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.minimalna_liczba_pomiarow, bool)
            or not isinstance(self.minimalna_liczba_pomiarow, int)
            or self.minimalna_liczba_pomiarow < 3
        ):
            raise ValueError("Klasyfikacja i EKF wymagają co najmniej trzech pomiarów.")
        for wartosc, nazwa in (
            (self.okno_klasyfikacji, "Okno klasyfikacji"),
            (self.okno_ekf, "Okno EKF"),
            (self.okres_aktualizacji_predykcji, "Okres aktualizacji predykcji"),
            (self.timeout_sledzenia, "Timeout śledzenia"),
        ):
            if not math.isfinite(wartosc) or wartosc <= 0:
                raise ValueError(f"{nazwa} musi być skończony i dodatni.")
        if not math.isfinite(self.domyslna_wartosc_strefy) or self.domyslna_wartosc_strefy < 0:
            raise ValueError("Domyślna wartość strefy musi być skończona i nieujemna.")
        wartosci = dict(self.wartosci_stref)
        object.__setattr__(self, "wartosci_stref", wartosci)
        if any(not isinstance(nazwa, str) or not nazwa.strip() for nazwa in wartosci):
            raise ValueError("Nazwy stref w konfiguracji nie mogą być puste.")
        if any(not math.isfinite(v) or v < 0 for v in wartosci.values()):
            raise ValueError("Wartości stref muszą być skończone i nieujemne.")
        if not 0 <= self.prawdopodobienstwo_przechwycenia <= 1:
            raise ValueError("Prawdopodobieństwo przechwycenia musi należeć do [0, 1].")


@dataclass(frozen=True)
class StanSledzenia:
    """Lekki opis śledzenia przeznaczony dla telemetrii i wizualizacji."""

    cel_id: int
    liczba_pomiarow: int
    ostatni_pomiar: float
    klasa: str | None
    pewnosc_klasyfikacji: float | None
    strefa: str | None
    przewidywany_czas_uderzenia: float | None
    przewidywany_punkt_uderzenia: tuple[float, float, float] | None


@dataclass(frozen=True)
class AktualizacjaObrony:
    """Pełny pakiet danych wysyłany po jednym skanie radaru."""

    czas: float
    stan_dzialka: StanDzialka
    decyzja: DecyzjaPlanisty
    sledzenia: tuple[StanSledzenia, ...]
    nowe_komendy: tuple[KomendaStrzalu, ...] = ()


@dataclass
class _Sledzenie:
    pomiary: list[Measurement] = field(default_factory=list)
    ostatni_pomiar: float = 0.0
    klasa: str | None = None
    prawdopodobienstwa: dict[str, float] = field(default_factory=dict)
    estymaty: list[EkfEstimate] = field(default_factory=list)
    predykcja: Prediction | None = None
    ostatnia_aktualizacja_predykcji: float | None = None


class SterownikObrony:
    """Stanowy, przyczynowy sterownik pracujący na kolejnych skanach radaru."""

    def __init__(
        self,
        model: ModelKlasyfikacji,
        strefy: tuple[ProtectedZone, ...],
        planista: PlanistaObrony,
        *,
        radar_config: RadarConfig | None = None,
        wiatr: Sequence[float] = (0.0, 0.0, 0.0),
        konfiguracja: KonfiguracjaIntegracji | None = None,
    ) -> None:
        self.model = model
        self.strefy = strefy
        self.planista = planista
        self.sterownik_dzialka = SterownikDzialka(
            planista.dzialko, planista=planista
        )
        self.radar_config = radar_config or RadarConfig()
        if len(wiatr) != 3 or not all(math.isfinite(x) for x in wiatr):
            raise ValueError("Wiatr musi zawierać trzy skończone składowe.")
        self.wiatr = (float(wiatr[0]), float(wiatr[1]), float(wiatr[2]))
        self.konfiguracja = konfiguracja or KonfiguracjaIntegracji()
        self._sledzenia: dict[int, _Sledzenie] = {}
        self._zneutralizowane: set[int] = set()
        self._oczekujace_komendy: list[KomendaStrzalu] = []

    @property
    def czas(self) -> float:
        return self.planista.dzialko.czas

    @property
    def zneutralizowane(self) -> tuple[int, ...]:
        return tuple(sorted(self._zneutralizowane))

    def krok_do(self, czas: float) -> tuple[KomendaStrzalu, ...]:
        """Przesuń działko do czasu absolutnego i zwróć powstałe komendy."""
        if not math.isfinite(czas) or czas < self.czas - 1e-9:
            raise ValueError("Nie można cofnąć zegara sterownika.")
        if czas <= self.czas + 1e-12:
            return ()
        komendy = self.sterownik_dzialka.krok_do(czas)
        oczekujace = tuple(self._oczekujace_komendy)
        self._oczekujace_komendy.clear()
        return (*oczekujace, *komendy)

    def zglos_wynik(self, wynik: WynikStrzalu) -> DecyzjaPlanisty:
        """Przekaż fizyczny wynik strzału i zakończ śledzenie po trafieniu."""
        self.sterownik_dzialka.opublikuj_wynik(wynik)
        self.sterownik_dzialka.przetworz_zdarzenia_do(wynik.czas)
        self._oczekujace_komendy.extend(self.sterownik_dzialka.pobierz_komendy())
        decyzja = self.planista.decyzja
        if wynik.status is StatusWynikuStrzalu.TRAFIENIE:
            self._zneutralizowane.add(wynik.cel_id)
            self._sledzenia.pop(wynik.cel_id, None)
        return decyzja

    def pobierz_komendy(self) -> tuple[KomendaStrzalu, ...]:
        """Pobierz komendy powstałe po wyniku fizycznym."""
        komendy = tuple(self._oczekujace_komendy)
        self._oczekujace_komendy.clear()
        return komendy

    def przetworz_skan(self, skan: RadarScan) -> AktualizacjaObrony:
        """Przetwórz jeden skan bez korzystania z przyszłych pomiarów."""
        if not math.isfinite(skan.t):
            raise ValueError("Czas skanu musi być skończony.")
        komendy = self.krok_do(skan.t)
        zmienione: set[int] = set()
        for detekcja in skan.detections:
            if (
                isinstance(detekcja.target_id, bool)
                or not isinstance(detekcja.target_id, int)
                or detekcja.target_id < 0
            ):
                raise ValueError("Identyfikator detekcji musi być nieujemną liczbą całkowitą.")
            if detekcja.target_id in zmienione:
                raise ValueError("Skan zawiera więcej niż jedną detekcję tego samego celu.")
            if not math.isfinite(detekcja.measurement.t) or detekcja.measurement.t > skan.t + 1e-9:
                raise ValueError("Pomiar nie może pochodzić z przyszłości względem skanu.")
            if len(detekcja.measurement.position) != 3 or not np.all(
                np.isfinite(detekcja.measurement.position)
            ):
                raise ValueError("Pozycja pomiaru musi zawierać trzy skończone współrzędne.")
            if detekcja.target_id in self._zneutralizowane:
                continue
            sledzenie = self._sledzenia.setdefault(detekcja.target_id, _Sledzenie())
            if sledzenie.pomiary and detekcja.measurement.t <= sledzenie.pomiary[-1].t:
                raise ValueError("Pomiary jednego celu muszą mieć rosnący czas.")
            sledzenie.pomiary.append(detekcja.measurement)
            sledzenie.ostatni_pomiar = skan.t
            zmienione.add(detekcja.target_id)

        wygasle = [
            cel_id
            for cel_id, sledzenie in self._sledzenia.items()
            if skan.t - sledzenie.ostatni_pomiar > self.konfiguracja.timeout_sledzenia
        ]
        for cel_id in wygasle:
            self._sledzenia.pop(cel_id)
            self.sterownik_dzialka.usun_prognoze(skan.t, cel_id)

        prognozy = []
        for cel_id in sorted(zmienione):
            prognoza = self._aktualizuj_sledzenie(cel_id, self._sledzenia[cel_id])
            if prognoza is not None:
                prognozy.append(prognoza)
        self.sterownik_dzialka.przetworz_prognozy(skan.t, prognozy)
        natychmiastowe = self.sterownik_dzialka.pobierz_komendy()
        return self.migawka(nowe_komendy=(*komendy, *natychmiastowe))

    def migawka(
        self, *, nowe_komendy: tuple[KomendaStrzalu, ...] = ()
    ) -> AktualizacjaObrony:
        """Zwróć dane, które model fizyczny może bezpośrednio wizualizować."""
        sledzenia = tuple(
            self._stan_sledzenia(cel_id, sledzenie)
            for cel_id, sledzenie in sorted(self._sledzenia.items())
        )
        return AktualizacjaObrony(
            czas=self.czas,
            stan_dzialka=self.planista.stan_dzialka(),
            decyzja=self.planista.decyzja,
            sledzenia=sledzenia,
            nowe_komendy=nowe_komendy,
        )

    def _aktualizuj_sledzenie(
        self, cel_id: int, sledzenie: _Sledzenie
    ) -> PrognozaCelu | None:
        if len(sledzenie.pomiary) < self.konfiguracja.minimalna_liczba_pomiarow:
            return None
        koniec = sledzenie.pomiary[-1].t
        if (
            sledzenie.ostatnia_aktualizacja_predykcji is not None
            and koniec - sledzenie.ostatnia_aktualizacja_predykcji
            < self.konfiguracja.okres_aktualizacji_predykcji - 1e-9
        ):
            return None
        poczatek = koniec - self.konfiguracja.okno_klasyfikacji
        wybrane = [pomiar for pomiar in sledzenie.pomiary if pomiar.t >= poczatek]
        minimum = self.konfiguracja.minimalna_liczba_pomiarow
        if len(wybrane) < minimum:
            wybrane = sledzenie.pomiary[-minimum:]
        prawdopodobienstwa = _klasyfikuj(self.model, wybrane)
        klasa = max(prawdopodobienstwa, key=lambda name: prawdopodobienstwa[name])
        try:
            model_ruchu = motion_for_kind(klasa)
        except KeyError as blad:
            raise ValueError(f"Klasyfikator zwrócił nieznaną klasę: {klasa!r}.") from blad
        konfiguracja_ekf = EkfConfig(
            motion=model_ruchu,
            position_std=self.radar_config.position_std,
            wind=self.wiatr,
        )
        poczatek_ekf = koniec - self.konfiguracja.okno_ekf
        pomiary_ekf = [pomiar for pomiar in sledzenie.pomiary if pomiar.t >= poczatek_ekf]
        if len(pomiary_ekf) < minimum:
            pomiary_ekf = sledzenie.pomiary[-minimum:]
        estymaty = list(track_ekf(pomiary_ekf, konfiguracja_ekf))
        if not estymaty:
            return None
        predykcja = predict(estymaty[-1], self.strefy, history=estymaty)
        sledzenie.klasa = klasa
        sledzenie.prawdopodobienstwa = prawdopodobienstwa
        sledzenie.estymaty = estymaty
        sledzenie.predykcja = predykcja
        sledzenie.ostatnia_aktualizacja_predykcji = koniec
        if len(predykcja.path.t) < 2 or predykcja.path.impact_time <= koniec + 1e-9:
            # Predyktor zwraca taki tor, gdy estymowany obiekt jest już przy ziemi.
            # Nie jest to okno przechwycenia, więc usuń ewentualny starszy plan.
            self.sterownik_dzialka.usun_prognoze(koniec, cel_id)
            return None
        wartosc = self.konfiguracja.wartosci_stref.get(
            predykcja.zone or "", self.konfiguracja.domyslna_wartosc_strefy
        )
        return PrognozaCelu.z_predykcji(
            cel_id=cel_id,
            klasa=klasa,
            predykcja=predykcja,
            czas_otrzymania=koniec,
            wartosc_strat=wartosc,
            prawdopodobienstwo_zagrozenia=1.0 if predykcja.zone is not None else 0.0,
            prawdopodobienstwo_przechwycenia=(
                self.konfiguracja.prawdopodobienstwo_przechwycenia
            ),
            prawdopodobienstwa_klas=prawdopodobienstwa,
        )

    @staticmethod
    def _stan_sledzenia(cel_id: int, sledzenie: _Sledzenie) -> StanSledzenia:
        predykcja = sledzenie.predykcja
        punkt = None
        if predykcja is not None:
            punkt = (
                float(predykcja.impact_point[0]),
                float(predykcja.impact_point[1]),
                float(predykcja.impact_point[2]),
            )
        pewnosc = None
        if sledzenie.klasa is not None:
            pewnosc = sledzenie.prawdopodobienstwa[sledzenie.klasa]
        return StanSledzenia(
            cel_id=cel_id,
            liczba_pomiarow=len(sledzenie.pomiary),
            ostatni_pomiar=sledzenie.ostatni_pomiar,
            klasa=sledzenie.klasa,
            pewnosc_klasyfikacji=pewnosc,
            strefa=None if predykcja is None else predykcja.zone,
            przewidywany_czas_uderzenia=(
                None if predykcja is None else predykcja.impact_time
            ),
            przewidywany_punkt_uderzenia=punkt,
        )


@dataclass(frozen=True)
class KonfiguracjaLokalnejFizyki:
    """Zastępczy model kolizji używany do testu end-to-end."""

    promien_neutralizacji: float = 30.0
    promien_pocisku: float = 0.1
    masa_pocisku: float = 1.0
    srednica_pocisku: float = 0.03
    cd_pocisku: float = 0.0
    dt: float = 0.02

    def __post_init__(self) -> None:
        for wartosc, nazwa in (
            (self.promien_neutralizacji, "Promień neutralizacji"),
            (self.promien_pocisku, "Promień pocisku"),
            (self.masa_pocisku, "Masa pocisku"),
            (self.srednica_pocisku, "Średnica pocisku"),
            (self.dt, "Krok symulacji pocisku"),
        ):
            if not math.isfinite(wartosc) or wartosc <= 0:
                raise ValueError(f"{nazwa} musi być skończony i dodatni.")
        if not math.isfinite(self.cd_pocisku) or self.cd_pocisku < 0:
            raise ValueError("Współczynnik oporu pocisku musi być nieujemny.")


@dataclass(frozen=True)
class PrzebiegObrony:
    """Wynik lokalnej próby całego łańcucha oraz dane do wizualizacji."""

    aktualizacje: tuple[AktualizacjaObrony, ...]
    komendy: tuple[KomendaStrzalu, ...]
    wyniki: tuple[WynikStrzalu, ...]
    zneutralizowane: tuple[int, ...]
    niezneutralizowane_zagrozenia: tuple[int, ...]

    @property
    def trafienia(self) -> int:
        return sum(w.status is StatusWynikuStrzalu.TRAFIENIE for w in self.wyniki)

    @property
    def chybienia(self) -> int:
        return sum(w.status is StatusWynikuStrzalu.CHYBIENIE for w in self.wyniki)

    @property
    def anulowane(self) -> int:
        return sum(w.status is StatusWynikuStrzalu.ANULOWANY for w in self.wyniki)


def _wynik_lokalnej_fizyki(
    komenda: KomendaStrzalu,
    scenario: Scenario,
    konfiguracja: KonfiguracjaLokalnejFizyki,
) -> WynikStrzalu:
    rekord = next((r for r in scenario.threats if r.target_id == komenda.cel_id), None)
    if rekord is None:
        raise ValueError(f"Scenariusz nie zawiera celu #{komenda.cel_id}.")
    czas_max = max(0.1, rekord.trajectory.impact_time - komenda.czas)
    predkosc = float(np.linalg.norm(komenda.predkosc_poczatkowa))
    pocisk = lot_pocisku(
        Strzal(
            czas=komenda.czas,
            cel_id=komenda.cel_id,
            pozycja=komenda.pozycja_wylotowa,
            azymut=komenda.azymut,
            kat_lufy=komenda.kat_lufy,
        ),
        ParametryPocisku(
            predkosc=predkosc,
            masa=konfiguracja.masa_pocisku,
            srednica=konfiguracja.srednica_pocisku,
            cd=konfiguracja.cd_pocisku,
            dt=konfiguracja.dt,
            czas_max=czas_max,
        ),
    )
    trafienie = sprawdz_trafienie(
        pocisk,
        rekord.trajectory,
        promien_celu=konfiguracja.promien_neutralizacji,
        promien_pocisku=konfiguracja.promien_pocisku,
    )
    if trafienie.trafiony and trafienie.czas_najblizszy is not None:
        czas = trafienie.czas_najblizszy
        pozycja = rekord.trajectory.sample(np.array([czas]))[0, :3]
        punkt = (float(pozycja[0]), float(pozycja[1]), float(pozycja[2]))
        status = StatusWynikuStrzalu.TRAFIENIE
    else:
        czas = trafienie.czas_najblizszy
        if czas is None:
            czas = min(pocisk.impact_time, rekord.trajectory.impact_time)
        czas = max(komenda.czas, czas)
        punkt = None
        status = StatusWynikuStrzalu.CHYBIENIE
    return WynikStrzalu(
        strzal_id=komenda.strzal_id,
        cel_id=komenda.cel_id,
        czas=czas,
        status=status,
        punkt=punkt,
    )


def uruchom_lokalna_symulacje(
    scenario: Scenario,
    model: ModelKlasyfikacji,
    rng: np.random.Generator,
    *,
    radar_config: RadarConfig | None = None,
    dzialko: Dzialko | None = None,
    konfiguracja_planisty: KonfiguracjaPlanisty | None = None,
    konfiguracja_integracji: KonfiguracjaIntegracji | None = None,
    konfiguracja_fizyki: KonfiguracjaLokalnejFizyki | None = None,
    model_pocisku: ModelPocisku | None = None,
) -> PrzebiegObrony:
    """Uruchom lokalny test radar → predykcja → działko → kolizja."""
    radar_config = radar_config or RadarConfig()
    konfiguracja_fizyki = konfiguracja_fizyki or KonfiguracjaLokalnejFizyki()
    identyfikatory = [rekord.target_id for rekord in scenario.threats]
    if len(identyfikatory) != len(set(identyfikatory)):
        raise ValueError("Scenariusz zawiera powtórzone identyfikatory celów.")
    planista = PlanistaObrony(
        dzialko or Dzialko(), konfiguracja_planisty, model_pocisku=model_pocisku
    )
    sterownik = SterownikObrony(
        model,
        scenario.config.zones,
        planista,
        radar_config=radar_config,
        wiatr=tuple(float(skladowa) for skladowa in scenario.wind),
        konfiguracja=konfiguracja_integracji,
    )
    oczekujace: list[tuple[float, int, WynikStrzalu]] = []
    aktualizacje: list[AktualizacjaObrony] = []
    komendy: list[KomendaStrzalu] = []
    wyniki: list[WynikStrzalu] = []

    def zaplanuj(nowe: tuple[KomendaStrzalu, ...]) -> None:
        for komenda in nowe:
            komendy.append(komenda)
            wynik = _wynik_lokalnej_fizyki(komenda, scenario, konfiguracja_fizyki)
            heapq.heappush(oczekujace, (wynik.czas, wynik.strzal_id, wynik))

    def dojdz_do(czas: float) -> tuple[KomendaStrzalu, ...]:
        wygenerowane: list[KomendaStrzalu] = []
        while True:
            if oczekujace and oczekujace[0][0] <= czas + 1e-9:
                czas_wyniku = max(sterownik.czas, oczekujace[0][0])
                nowe = sterownik.krok_do(czas_wyniku)
                zaplanuj(nowe)
                wygenerowane.extend(nowe)
                if oczekujace and oczekujace[0][0] <= sterownik.czas + 1e-9:
                    _, _, wynik = heapq.heappop(oczekujace)
                    sterownik.zglos_wynik(wynik)
                    zaplanuj(sterownik.pobierz_komendy())
                    wyniki.append(wynik)
                    continue
            if sterownik.czas < czas - 1e-12:
                nowe = sterownik.krok_do(czas)
                zaplanuj(nowe)
                wygenerowane.extend(nowe)
                continue
            break
        return tuple(wygenerowane)

    for skan in scan_scenario(scenario, rng, radar_config):
        nowe_komendy = list(dojdz_do(skan.t))
        aktualizacja = sterownik.przetworz_skan(skan)
        zaplanuj(aktualizacja.nowe_komendy)
        nowe_komendy.extend(aktualizacja.nowe_komendy)
        # Obsłuż wynik o czasie równym bieżącemu taktowi.
        nowe_komendy.extend(dojdz_do(skan.t))
        aktualizacje.append(sterownik.migawka(nowe_komendy=tuple(nowe_komendy)))

    if scenario.threats:
        koniec = max(r.trajectory.impact_time for r in scenario.threats)
        dojdz_do(koniec)

    niezneutralizowane = tuple(
        sorted(
            r.target_id
            for r in scenario.threats
            if r.hit_zone is not None and r.target_id not in sterownik.zneutralizowane
        )
    )
    return PrzebiegObrony(
        aktualizacje=tuple(aktualizacje),
        komendy=tuple(komendy),
        wyniki=tuple(wyniki),
        zneutralizowane=sterownik.zneutralizowane,
        niezneutralizowane_zagrozenia=niezneutralizowane,
    )


def zapisz_przebieg_jsonl(przebieg: PrzebiegObrony, sciezka: Path) -> None:
    """Zapisz stabilny strumień zdarzeń do wykorzystania przez wizualizację."""
    sciezka.parent.mkdir(parents=True, exist_ok=True)
    zdarzenia: list[tuple[float, int, dict[str, Any]]] = []
    for aktualizacja in przebieg.aktualizacje:
        zdarzenia.append(
            (aktualizacja.czas, 0, {"typ": "stan_systemu", **asdict(aktualizacja)})
        )
    for komenda in przebieg.komendy:
        zdarzenia.append((komenda.czas, 1, {"typ": "komenda_strzalu", **asdict(komenda)}))
    for wynik in przebieg.wyniki:
        zdarzenia.append((wynik.czas, 2, {"typ": "wynik_strzalu", **asdict(wynik)}))
    podsumowanie = {
        "typ": "podsumowanie",
        "trafienia": przebieg.trafienia,
        "chybienia": przebieg.chybienia,
        "anulowane": przebieg.anulowane,
        "zneutralizowane": list(przebieg.zneutralizowane),
        "niezneutralizowane_zagrozenia": list(przebieg.niezneutralizowane_zagrozenia),
    }
    czasy = (
        [a.czas for a in przebieg.aktualizacje]
        + [k.czas for k in przebieg.komendy]
        + [w.czas for w in przebieg.wyniki]
    )
    czas_koncowy = max(czasy, default=0.0)
    zdarzenia.append((czas_koncowy, 3, podsumowanie))
    with sciezka.open("w", encoding="utf-8") as plik:
        for _, _, zdarzenie in sorted(zdarzenia, key=lambda x: (x[0], x[1])):
            plik.write(json.dumps(zdarzenie, ensure_ascii=False) + "\n")
