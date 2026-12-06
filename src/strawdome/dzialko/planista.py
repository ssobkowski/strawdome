"""Planowanie kolejności przechwyceń na podstawie wielu prognoz."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from .balistyka import ModelPocisku, UproszczonyModelPocisku
from .celowanie import Celowanie, wyznacz_celowanie
from .dzialko import Dzialko, StanDzialka
from .kontrakty import (
    DecyzjaPlanisty,
    KomendaStrzalu,
    OcenaCelu,
    PrognozaCelu,
    StatusWynikuStrzalu,
    WynikStrzalu,
)


class TrybOceny(StrEnum):
    WARTOSC = "wartosc"
    RYZYKO = "ryzyko"


@dataclass(frozen=True)
class KonfiguracjaPlanisty:
    """Parametry pocisku i ograniczenia wyszukiwania planu.

    ``maksymalna_liczba_strzalow_na_cel`` pozostaje wyłącznie dla zgodności
    wstecznej. Planista nie używa tej wartości jako limitu powtórzeń; wynik
    strzału rozstrzyga, czy cel może być ponownie rozważony.
    """

    predkosc_pocisku: float = 500.0
    czas_lotu_max: float = 30.0
    typ_pocisku: str = "interceptor"
    wagi_klas: dict[str, float] = field(default_factory=dict)
    szerokosc_wiazki: int = 64
    maksymalna_liczba_celow: int = 20
    maksymalna_liczba_strzalow_na_cel: int = field(
        default=3,
        metadata={"deprecated": True, "description": "Nieaktywne; zachowane dla zgodności API."},
    )
    tryb_oceny: TrybOceny = TrybOceny.WARTOSC
    waga_pilnosci: float = 1.0
    waga_wartosci: float = 1.0
    waga_bliskosci_strefy: float = 0.25
    waga_czasu_obrotu: float = 0.25
    waga_czasu_lotu: float = 0.25
    skala_pilnosci: float = 30.0
    skala_czasu: float = 30.0
    preferencja_toru: str = "niski"
    wiatr: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        for wartosc, nazwa in (
            (self.predkosc_pocisku, "Prędkość pocisku"),
            (self.czas_lotu_max, "Maksymalny czas lotu"),
        ):
            if not math.isfinite(wartosc) or wartosc <= 0:
                raise ValueError(f"{nazwa} musi być skończony i dodatni.")
        if not isinstance(self.typ_pocisku, str) or not self.typ_pocisku.strip():
            raise ValueError("Typ pocisku nie może być pusty.")
        for wartosc, nazwa in (
            (self.szerokosc_wiazki, "Szerokość wiązki"),
            (self.maksymalna_liczba_celow, "Maksymalna liczba celów"),
            (self.maksymalna_liczba_strzalow_na_cel, "Maksymalna liczba strzałów na cel"),
        ):
            if isinstance(wartosc, bool) or not isinstance(wartosc, int) or wartosc <= 0:
                raise ValueError(f"{nazwa} musi być dodatnią liczbą całkowitą.")
        wagi = dict(self.wagi_klas)
        object.__setattr__(self, "wagi_klas", wagi)
        if any(not isinstance(klasa, str) or not klasa.strip() for klasa in wagi):
            raise ValueError("Nazwy klas w konfiguracji nie mogą być puste.")
        if any(not math.isfinite(waga) or waga < 0 for waga in wagi.values()):
            raise ValueError("Wagi klas muszą być skończone i nieujemne.")
        try:
            object.__setattr__(self, "tryb_oceny", TrybOceny(self.tryb_oceny))
        except ValueError as blad:
            raise ValueError("Nieznany tryb oceny planu.") from blad
        for wartosc, nazwa in (
            (self.waga_pilnosci, "Waga pilności"),
            (self.waga_wartosci, "Waga wartości"),
            (self.waga_bliskosci_strefy, "Waga bliskości strefy"),
            (self.waga_czasu_obrotu, "Waga czasu obrotu"),
            (self.waga_czasu_lotu, "Waga czasu lotu"),
            (self.skala_pilnosci, "Skala pilności"),
            (self.skala_czasu, "Skala czasu"),
        ):
            if not math.isfinite(wartosc) or wartosc < 0:
                raise ValueError(f"{nazwa} musi być skończona i nieujemna.")
        if self.skala_pilnosci <= 0 or self.skala_czasu <= 0:
            raise ValueError("Skale czasu muszą być dodatnie.")
        if self.preferencja_toru not in ("niski", "wysoki", "automatyczny"):
            raise ValueError("Nieznana preferencja toru.")
        if len(self.wiatr) != 3 or not all(math.isfinite(float(x)) for x in self.wiatr):
            raise ValueError("Wiatr musi zawierać trzy skończone liczby.")


@dataclass(frozen=True)
class _StanPlanowania:
    czas: float
    azymut: float
    kat_lufy: float
    amunicja: int
    gotowe_od: float


@dataclass(frozen=True)
class _Kandydat:
    prognoza: PrognozaCelu
    celowanie: Celowanie
    czas_strzalu: float
    punkt_przechwycenia: tuple[float, float, float]
    redukcja_strat: float
    ocena: float
    czas_do_uderzenia: float
    czas_obrotu: float
    czas_lotu: float
    odleglosc_od_srodka_strefy: float | None


@dataclass(frozen=True)
class _Wezel:
    stan: _StanPlanowania
    pozostale: tuple[int, ...]
    plan: tuple[_Kandydat, ...]
    ocena: float


class PlanistaObrony:
    """Steruje jednym działkiem na podstawie aktualnych prognoz celów.

    Plan jest liczony w horyzoncie całej dostarczonej trajektorii. Wykonywana
    jest tylko pierwsza decyzja, a po każdej aktualizacji lub komendzie strzału
    plan jest liczony ponownie (planowanie kroczące).
    """

    def __init__(
        self,
        dzialko: Dzialko,
        konfiguracja: KonfiguracjaPlanisty | None = None,
        *,
        model_pocisku: ModelPocisku | None = None,
    ) -> None:
        self.dzialko = dzialko
        self.konfiguracja = konfiguracja or KonfiguracjaPlanisty()
        self.model_pocisku = model_pocisku or UproszczonyModelPocisku(
            predkosc_wylotowa=self.konfiguracja.predkosc_pocisku,
            czas_lotu_max=self.konfiguracja.czas_lotu_max,
            typ=self.konfiguracja.typ_pocisku,
            wiatr=self.konfiguracja.wiatr,
        )
        self._prognozy: dict[int, PrognozaCelu] = {}
        self._aktywne_strzaly: dict[int, int] = {}
        self._zakonczone: set[int] = set()
        self._strzaly: dict[int, KomendaStrzalu] = {}
        self._kolejny_strzal_id = 0
        self._plan: tuple[_Kandydat, ...] = ()
        self._decyzja = DecyzjaPlanisty(
            czas=dzialko.czas,
            dzialko_id=dzialko.dzialko_id,
            wybrany_cel_id=None,
            kolejnosc_celow=(),
            oceny=(),
        )

    @property
    def decyzja(self) -> DecyzjaPlanisty:
        """Ostatnia decyzja przeznaczona również dla wizualizacji."""
        return self._decyzja

    def stan_dzialka(self) -> StanDzialka:
        """Zwróć bieżący stan działka do animacji."""
        return self.dzialko.stan()

    def aktualizuj_prognozy(self, prognozy: list[PrognozaCelu]) -> DecyzjaPlanisty:
        """Dodaj lub zastąp prognozy, ignorując spóźnione aktualizacje."""
        identyfikatory = [prognoza.cel_id for prognoza in prognozy]
        if len(identyfikatory) != len(set(identyfikatory)):
            raise ValueError("Aktualizacja zawiera powtórzony identyfikator celu.")
        for prognoza in prognozy:
            poprzednia = self._prognozy.get(prognoza.cel_id)
            if poprzednia is not None and prognoza.czas_otrzymania < poprzednia.czas_otrzymania:
                continue
            if prognoza.cel_id not in self._zakonczone:
                self._prognozy[prognoza.cel_id] = prognoza
        self._przeplanuj()
        return self._decyzja

    def usun_prognoze(self, cel_id: int) -> None:
        """Usuń cel, którego predyktor nie śledzi już w scenariuszu."""
        self._prognozy.pop(cel_id, None)
        self._aktywne_strzaly.pop(cel_id, None)
        self._zakonczone.add(cel_id)
        self._przeplanuj()

    def zarejestruj_wynik(self, wynik: WynikStrzalu) -> DecyzjaPlanisty:
        """Rozstrzygnij aktywny strzał i odśwież plan.

        Trafienie kończy obsługę celu. Chybienie i anulowanie zwalniają cel,
        który może zostać oceniony ponownie razem z pozostałymi celami.
        """
        aktywny = self._aktywne_strzaly.get(wynik.cel_id)
        if aktywny is None:
            raise ValueError(f"Brak aktywnego strzału dla celu {wynik.cel_id}.")
        if aktywny != wynik.strzal_id:
            raise ValueError("Wynik dotyczy innego strzału przypisanego do celu.")
        self._aktywne_strzaly.pop(wynik.cel_id)
        if wynik.status is StatusWynikuStrzalu.TRAFIENIE:
            self._zakonczone.add(wynik.cel_id)
            self._prognozy.pop(wynik.cel_id, None)
        self._przeplanuj()
        return self._decyzja

    def wykonaj_gotowe(self) -> tuple[KomendaStrzalu, ...]:
        """Oddaj strzały możliwe dokładnie w bieżącej chwili bez przesuwania zegara."""
        komendy: list[KomendaStrzalu] = []
        while self._plan and self._plan[0].czas_strzalu <= self.dzialko.czas + 1e-9:
            komenda = self._oddaj_strzal(self._plan[0])
            if komenda is None:
                break
            komendy.append(komenda)
        return tuple(komendy)

    def krok(self, dt: float) -> tuple[KomendaStrzalu, ...]:
        """Przesuń sterownik w czasie i zwróć komendy powstałe w tym kroku."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Krok czasu musi być skończony i dodatni.")

        pozostalo = dt
        komendy: list[KomendaStrzalu] = []
        while pozostalo > 1e-12:
            if not self._plan:
                self.dzialko.krok(pozostalo)
                pozostalo = 0.0
                continue

            kandydat = self._plan[0]
            do_strzalu = max(0.0, kandydat.czas_strzalu - self.dzialko.czas)
            if do_strzalu > pozostalo:
                self.dzialko.krok(pozostalo)
                pozostalo = 0.0
                continue
            if do_strzalu > 1e-12:
                self.dzialko.krok(do_strzalu)
                pozostalo -= do_strzalu

            komenda = self._oddaj_strzal(kandydat)
            if komenda is None:
                # Chroni przed pętlą w przypadku rozbieżności zaokrągleń czasu.
                krok_awaryjny = min(pozostalo, 1e-9)
                if krok_awaryjny <= 0:
                    break
                self.dzialko.krok(krok_awaryjny)
                pozostalo -= krok_awaryjny
                continue

            komendy.append(komenda)

        self._przeplanuj()
        return tuple(komendy)

    def _redukcja_strat(self, prognoza: PrognozaCelu) -> float:
        if prognoza.strefa is None:
            return 0.0
        if prognoza.prawdopodobienstwa_klas:
            waga_klasy = sum(
                prawdopodobienstwo * self.konfiguracja.wagi_klas.get(klasa, 1.0)
                for klasa, prawdopodobienstwo in prognoza.prawdopodobienstwa_klas.items()
            )
        else:
            waga_klasy = self.konfiguracja.wagi_klas.get(prognoza.klasa, 1.0)
        return (
            prognoza.wartosc_strat
            * waga_klasy
            * prognoza.prawdopodobienstwo_zagrozenia
            * prognoza.prawdopodobienstwo_przechwycenia
        )

    def _czas_do_uderzenia(self, prognoza: PrognozaCelu, teraz: float) -> float:
        if prognoza.czas_do_uderzenia is not None:
            uplynelo = max(0.0, teraz - prognoza.czas_otrzymania)
            return max(0.0, prognoza.czas_do_uderzenia - uplynelo)
        return max(0.0, float(prognoza.tor.t[-1]) - teraz)

    def _odleglosc_od_srodka(self, prognoza: PrognozaCelu) -> float | None:
        if prognoza.srodek_strefy is None:
            return None
        punkt = prognoza.tor.states[-1, :3]
        return float(np.linalg.norm(punkt - np.asarray(prognoza.srodek_strefy)))

    def _ocena_bazowa(self, prognoza: PrognozaCelu, teraz: float) -> float:
        czas = self._czas_do_uderzenia(prognoza, teraz)
        pilnosc = 1.0 / (1.0 + czas / self.konfiguracja.skala_pilnosci)
        wartosc = self._redukcja_strat(prognoza)
        if self.konfiguracja.tryb_oceny is TrybOceny.RYZYKO:
            wartosc = (
                prognoza.wartosc_strat
                * prognoza.prawdopodobienstwo_zagrozenia
                * (1.0 - prognoza.prawdopodobienstwo_przechwycenia)
            )
        odleglosc = self._odleglosc_od_srodka(prognoza)
        bliskosc = 1.0
        if odleglosc is not None and prognoza.promien_strefy is not None:
            bliskosc = float(np.clip(1.0 - odleglosc / prognoza.promien_strefy, 0.0, 1.0))
        return (
            self.konfiguracja.waga_wartosci * wartosc
            + self.konfiguracja.waga_pilnosci * pilnosc
            + self.konfiguracja.waga_bliskosci_strefy * bliskosc
        )

    def _ocena_kandydata(
        self,
        prognoza: PrognozaCelu,
        teraz: float,
        czas_do_uderzenia: float,
        czas_obrotu: float,
        czas_lotu: float,
        odleglosc: float | None,
    ) -> float:
        ocena = self._ocena_bazowa(prognoza, teraz)
        return (
            ocena
            - self.konfiguracja.waga_czasu_obrotu * czas_obrotu / self.konfiguracja.skala_czasu
            - self.konfiguracja.waga_czasu_lotu * czas_lotu / self.konfiguracja.skala_czasu
        )

    def _stan_poczatkowy(self) -> _StanPlanowania:
        amunicja = self.dzialko.amunicja
        if self.dzialko.koniec_przeladowania is not None:
            amunicja = self.dzialko.pojemnosc_magazynka
        return _StanPlanowania(
            czas=self.dzialko.czas,
            azymut=self.dzialko.azymut.kat,
            kat_lufy=self.dzialko.kat_lufy.kat,
            amunicja=amunicja,
            gotowe_od=self.dzialko.czas + self.dzialko.czas_do_odblokowania(),
        )

    def _kandydat(self, prognoza: PrognozaCelu, stan: _StanPlanowania) -> _Kandydat | None:
        czas_strzalu = max(stan.czas, stan.gotowe_od, float(prognoza.tor.t[0]))
        celowanie: Celowanie | None = None
        for _ in range(3):
            celowanie = self._wyznacz_celowanie(prognoza, czas_strzalu)
            if celowanie is None:
                return None
            czas_obrotu = max(
                abs(math.remainder(celowanie.azymut - stan.azymut, 360.0))
                / self.dzialko.azymut.predkosc_obrotu,
                abs(celowanie.kat_lufy - stan.kat_lufy) / self.dzialko.kat_lufy.predkosc_obrotu,
            )
            nowy_czas = max(
                stan.gotowe_od,
                stan.czas + czas_obrotu,
                float(prognoza.tor.t[0]),
            )
            if abs(nowy_czas - czas_strzalu) < 1e-6:
                break
            czas_strzalu = nowy_czas
        else:
            celowanie = self._wyznacz_celowanie(prognoza, czas_strzalu)

        if celowanie is None:
            return None
        punkt = prognoza.tor.sample(np.array([celowanie.czas_spotkania]))[0, :3]
        punkt_przechwycenia = (float(punkt[0]), float(punkt[1]), float(punkt[2]))
        czas_obrotu = max(
            abs(math.remainder(celowanie.azymut - stan.azymut, 360.0))
            / self.dzialko.azymut.predkosc_obrotu,
            abs(celowanie.kat_lufy - stan.kat_lufy) / self.dzialko.kat_lufy.predkosc_obrotu,
        )
        czas_lotu = max(0.0, celowanie.czas_spotkania - czas_strzalu)
        czas_do_uderzenia = self._czas_do_uderzenia(prognoza, stan.czas)
        odleglosc = self._odleglosc_od_srodka(prognoza)
        return _Kandydat(
            prognoza=prognoza,
            celowanie=celowanie,
            czas_strzalu=czas_strzalu,
            punkt_przechwycenia=punkt_przechwycenia,
            redukcja_strat=self._redukcja_strat(prognoza),
            ocena=self._ocena_kandydata(
                prognoza, stan.czas, czas_do_uderzenia, czas_obrotu, czas_lotu, odleglosc
            ),
            czas_do_uderzenia=czas_do_uderzenia,
            czas_obrotu=czas_obrotu,
            czas_lotu=czas_lotu,
            odleglosc_od_srodka_strefy=odleglosc,
        )

    def _wyznacz_celowanie(
        self, prognoza: PrognozaCelu, czas_strzalu: float
    ) -> Celowanie | None:
        """Użyj solvera dostarczonego przez model, jeśli go udostępnia.

        Minimalny model zachowuje dotychczasową balistykę. Model złożony może
        zaimplementować metodę ``wyznacz_celowanie`` i oprzeć ją na tym samym
        propagatorze, którego używa później model fizyczny.
        """
        solver = getattr(self.model_pocisku, "wyznacz_celowanie", None)
        if callable(solver):
            return solver(
                prognoza.tor,
                czas_strzalu,
                self.dzialko.pozycja,
                self.model_pocisku.czas_lotu_max,
            )
        return wyznacz_celowanie(
            prognoza.tor,
            czas_strzalu,
            self.dzialko.pozycja,
            self.model_pocisku.predkosc_wylotowa,
            self.model_pocisku.czas_lotu_max,
            self.konfiguracja.preferencja_toru,
            getattr(self.model_pocisku, "wiatr", (0.0, 0.0, 0.0)),
        )

    def _stan_po_strzale(self, stan: _StanPlanowania, kandydat: _Kandydat) -> _StanPlanowania:
        amunicja = stan.amunicja - 1
        gotowe_od = kandydat.czas_strzalu + self.dzialko.odstep_miedzy_strzalami
        if amunicja == 0:
            amunicja = self.dzialko.pojemnosc_magazynka
            gotowe_od = max(
                gotowe_od,
                kandydat.czas_strzalu + self.dzialko.czas_przeladowania,
            )
        return _StanPlanowania(
            czas=kandydat.czas_strzalu,
            azymut=kandydat.celowanie.azymut,
            kat_lufy=kandydat.celowanie.kat_lufy,
            amunicja=amunicja,
            gotowe_od=gotowe_od,
        )

    def _znajdz_plan(self, prognozy: dict[int, PrognozaCelu]) -> tuple[_Kandydat, ...]:
        identyfikatory = tuple(
            sorted(
                prognozy,
                key=lambda cel_id: self._ocena_bazowa(prognozy[cel_id], self.dzialko.czas),
                reverse=True,
            )[: self.konfiguracja.maksymalna_liczba_celow]
        )
        korzen = _Wezel(self._stan_poczatkowy(), identyfikatory, (), 0.0)
        wezly = [korzen]
        najlepszy = korzen

        for _ in range(len(identyfikatory)):
            rozszerzone: list[_Wezel] = []
            for wezel in wezly:
                for cel_id in wezel.pozostale:
                    kandydat = self._kandydat(prognozy[cel_id], wezel.stan)
                    if kandydat is None:
                        continue
                    pozostale = tuple(x for x in wezel.pozostale if x != cel_id)
                    nowy = _Wezel(
                        stan=self._stan_po_strzale(wezel.stan, kandydat),
                        pozostale=pozostale,
                        plan=(*wezel.plan, kandydat),
                        ocena=wezel.ocena + kandydat.ocena / (1.0 + len(wezel.plan)),
                    )
                    rozszerzone.append(nowy)
                    klucz_nowego = (nowy.ocena, -nowy.stan.czas)
                    klucz_najlepszego = (najlepszy.ocena, -najlepszy.stan.czas)
                    if klucz_nowego > klucz_najlepszego:
                        najlepszy = nowy
            if not rozszerzone:
                break

            def potencjal(wezel: _Wezel) -> tuple[float, float, float]:
                pozostaly_zysk = sum(self._ocena_bazowa(prognozy[cel_id], wezel.stan.czas)
                                     for cel_id in wezel.pozostale)
                return (
                    wezel.ocena + pozostaly_zysk,
                    wezel.ocena,
                    -wezel.stan.czas,
                )

            rozszerzone.sort(key=potencjal, reverse=True)
            wezly = rozszerzone[: self.konfiguracja.szerokosc_wiazki]
        return najlepszy.plan

    def _przeplanuj(self) -> None:
        teraz = self.dzialko.czas
        aktywne: dict[int, PrognozaCelu] = {}
        for cel_id, prognoza in self._prognozy.items():
            if cel_id in self._zakonczone or cel_id in self._aktywne_strzaly:
                continue
            if prognoza.strefa is None or self._redukcja_strat(prognoza) <= 0:
                continue
            if float(prognoza.tor.t[-1]) <= teraz:
                continue
            aktywne[cel_id] = prognoza

        self._plan = self._znajdz_plan(aktywne) if aktywne else ()
        pierwszy = self._plan[0] if self._plan else None
        if pierwszy is None:
            self.dzialko.anuluj_cel()
        else:
            self.dzialko.ustaw_cel(
                pierwszy.prognoza.cel_id,
                pierwszy.celowanie.azymut,
                pierwszy.celowanie.kat_lufy,
            )

        plan_po_id = {k.prognoza.cel_id: k for k in self._plan}
        oceny: list[OcenaCelu] = []
        for cel_id, prognoza in sorted(self._prognozy.items()):
            kandydat = plan_po_id.get(cel_id)
            powod: str | None = None
            if cel_id in self._zakonczone:
                powod = "cel zneutralizowany"
            elif cel_id in self._aktywne_strzaly:
                powod = "cel ma aktywny pocisk"
            elif prognoza.strefa is None:
                powod = "prognozowane uderzenie poza chronioną strefą"
            elif float(prognoza.tor.t[-1]) <= teraz:
                powod = "prognoza wygasła"
            elif kandydat is None:
                powod = "brak wykonalnego okna przechwycenia"
            oceny.append(
                OcenaCelu(
                    cel_id=cel_id,
                    klasa=prognoza.klasa,
                    strefa=prognoza.strefa,
                    oczekiwana_redukcja_strat=self._redukcja_strat(prognoza),
                    mozna_przechwycic=kandydat is not None,
                    planowany_czas_strzalu=None if kandydat is None else kandydat.czas_strzalu,
                    planowany_czas_przechwycenia=(
                        None if kandydat is None else kandydat.celowanie.czas_spotkania
                    ),
                    powod_odrzucenia=powod,
                    ocena=0.0 if kandydat is None else kandydat.ocena,
                    czas_do_uderzenia=self._czas_do_uderzenia(prognoza, teraz),
                    czas_obrotu=None if kandydat is None else kandydat.czas_obrotu,
                    czas_lotu_pocisku=None if kandydat is None else kandydat.czas_lotu,
                    odleglosc_od_srodka_strefy=self._odleglosc_od_srodka(prognoza),
                )
            )
        self._decyzja = DecyzjaPlanisty(
            czas=teraz,
            dzialko_id=self.dzialko.dzialko_id,
            wybrany_cel_id=None if pierwszy is None else pierwszy.prognoza.cel_id,
            kolejnosc_celow=tuple(k.prognoza.cel_id for k in self._plan),
            oceny=tuple(oceny),
        )

    def _oddaj_strzal(self, kandydat: _Kandydat) -> KomendaStrzalu | None:
        strzal = self.dzialko.strzel_do(kandydat.prognoza.cel_id)
        if strzal is None:
            return None
        komenda = self._utworz_komende(kandydat)
        self._strzaly[komenda.strzal_id] = komenda
        self._aktywne_strzaly[komenda.cel_id] = komenda.strzal_id
        self.dzialko.anuluj_cel()
        self._przeplanuj()
        return komenda

    def _utworz_komende(self, kandydat: _Kandydat) -> KomendaStrzalu:
        azymut = math.radians(kandydat.celowanie.azymut)
        kat_lufy = math.radians(kandydat.celowanie.kat_lufy)
        predkosc = kandydat.celowanie.predkosc_poczatkowa
        if predkosc is None:
            predkosc_wylotowa = self.model_pocisku.predkosc_wylotowa
            pozioma = predkosc_wylotowa * math.cos(kat_lufy)
            predkosc = (
                pozioma * math.sin(azymut),
                pozioma * math.cos(azymut),
                predkosc_wylotowa * math.sin(kat_lufy),
            )
        strzal_id = self._kolejny_strzal_id
        self._kolejny_strzal_id += 1
        return KomendaStrzalu(
            strzal_id=strzal_id,
            dzialko_id=self.dzialko.dzialko_id,
            cel_id=kandydat.prognoza.cel_id,
            czas=self.dzialko.czas,
            pozycja_wylotowa=self.dzialko.pozycja,
            predkosc_poczatkowa=predkosc,
            azymut=kandydat.celowanie.azymut,
            kat_lufy=kandydat.celowanie.kat_lufy,
            typ_pocisku=self.model_pocisku.typ,
            przewidywany_czas_przechwycenia=kandydat.celowanie.czas_spotkania,
            przewidywany_punkt_przechwycenia=kandydat.punkt_przechwycenia,
            czas_lotu_pocisku=kandydat.czas_lotu,
            wariant_toru=kandydat.celowanie.wariant_toru,
            czas_otrzymania_prognozy=kandydat.prognoza.czas_otrzymania,
            przewidywany_blad_przechwycenia=kandydat.celowanie.blad_przechwycenia,
        )
