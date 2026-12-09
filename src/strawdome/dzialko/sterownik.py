"""Produkcyjna granica integracyjna modułu działka."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from queue import PriorityQueue
from threading import Lock, get_ident

from .balistyka import ModelPocisku
from .dzialko import Dzialko, StanDzialka
from .kontrakty import DecyzjaPlanisty, KomendaStrzalu, PrognozaCelu, WynikStrzalu
from .planista import PlanistaObrony


@dataclass(frozen=True)
class AktualizacjaDzialka:
    czas: float
    stan_dzialka: StanDzialka
    decyzja: DecyzjaPlanisty
    nowe_komendy: tuple[KomendaStrzalu, ...] = ()


@dataclass(frozen=True)
class AktualizacjaPrognoz:
    czas: float
    prognozy: tuple[PrognozaCelu, ...]

    def __post_init__(self) -> None:
        identyfikatory = [prognoza.cel_id for prognoza in self.prognozy]
        if len(identyfikatory) != len(set(identyfikatory)):
            raise ValueError("Aktualizacja zawiera powtórzony identyfikator celu.")


@dataclass(frozen=True)
class UsunieciePrognozy:
    czas: float
    cel_id: int

    def __post_init__(self) -> None:
        if isinstance(self.cel_id, bool) or not isinstance(self.cel_id, int) or self.cel_id < 0:
            raise ValueError("Identyfikator celu musi być nieujemną liczbą całkowitą.")


type ZdarzenieDzialka = AktualizacjaPrognoz | UsunieciePrognozy | WynikStrzalu


class SterownikDzialka:
    """Sterownik przyjmujący prognozy, a nie surowe pomiary radaru."""

    def __init__(
        self,
        dzialko: Dzialko,
        model_pocisku: ModelPocisku | None = None,
        konfiguracja=None,
        *,
        planista: PlanistaObrony | None = None,
    ) -> None:
        self.dzialko = dzialko
        self.planista = planista or PlanistaObrony(
            dzialko, konfiguracja, model_pocisku=model_pocisku
        )
        self._kolejka: PriorityQueue[tuple[float, int, ZdarzenieDzialka]] = PriorityQueue()
        self._sekwencja = 0
        self._publikacja_lock = Lock()
        self._konsument_lock = Lock()
        self._konsument_id: int | None = None
        self._komendy: list[KomendaStrzalu] = []

    @property
    def czas(self) -> float:
        return self.dzialko.czas

    @property
    def stan_dzialka(self) -> StanDzialka:
        return self.planista.stan_dzialka()

    @property
    def decyzja(self) -> DecyzjaPlanisty:
        return self.planista.decyzja

    def opublikuj_prognozy(self, czas: float, prognozy: Sequence[PrognozaCelu]) -> None:
        self._opublikuj(czas, AktualizacjaPrognoz(czas, tuple(prognozy)))

    def usun_prognoze(self, czas: float, cel_id: int) -> None:
        self._opublikuj(czas, UsunieciePrognozy(czas, cel_id))

    def opublikuj_wynik(self, wynik: WynikStrzalu) -> None:
        """Przekaż wynik modelu fizycznego do kolejki zdarzeń działka."""
        self._opublikuj(wynik.czas, wynik)

    def zarejestruj_wynik(self, wynik: WynikStrzalu) -> AktualizacjaDzialka:
        """Zarejestruj wynik i zwróć aktualny stan po jego obsłużeniu."""
        self.opublikuj_wynik(wynik)
        # Model fizyczny może zgłosić wynik z chwilą wewnątrz już wykonanego
        # kroku świata. Nie cofamy zegara sterownika; wynik nadal jest
        # przetwarzany w kolejności zdarzeń.
        self.przetworz_zdarzenia_do(max(self.czas, wynik.czas))
        return self._migawka()

    def _opublikuj(self, czas: float, zdarzenie: ZdarzenieDzialka) -> None:
        if not math.isfinite(czas):
            raise ValueError("Czas zdarzenia musi być skończony.")
        with self._publikacja_lock:
            sekwencja = self._sekwencja
            self._sekwencja += 1
            self._kolejka.put((czas, sekwencja, zdarzenie))

    def przetworz_prognozy(
        self, czas: float, prognozy: Sequence[PrognozaCelu]
    ) -> AktualizacjaDzialka:
        self.opublikuj_prognozy(czas, prognozy)
        self.przetworz_zdarzenia_do(czas)
        return self._migawka()

    def przetworz_zdarzenia_do(self, czas: float) -> tuple[AktualizacjaDzialka, ...]:
        self._sprawdz_konsumenta()
        if not math.isfinite(czas) or czas < self.czas - 1e-9:
            raise ValueError("Nie można cofnąć zegara sterownika.")
        wynik: list[AktualizacjaDzialka] = []
        while self._ma_zdarzenie_do(czas):
            _, _, zdarzenie = self._kolejka.get()
            zdarzenie_czas = zdarzenie.czas
            self._przesun_do(zdarzenie_czas)
            if isinstance(zdarzenie, AktualizacjaPrognoz):
                self.planista.aktualizuj_prognozy(list(zdarzenie.prognozy))
            elif isinstance(zdarzenie, UsunieciePrognozy):
                self.planista.usun_prognoze(zdarzenie.cel_id)
            elif isinstance(zdarzenie, WynikStrzalu):
                self.planista.zarejestruj_wynik(zdarzenie)
            komendy = self.planista.wykonaj_gotowe()
            self._komendy.extend(komendy)
            wynik.append(self._migawka(komendy))
        self._przesun_do(czas)
        return tuple(wynik)

    def krok_do(self, czas: float) -> tuple[KomendaStrzalu, ...]:
        """Przetwórz zdarzenia do czasu i zwróć nowe komendy dla fizyki."""
        self.przetworz_zdarzenia_do(czas)
        return self.pobierz_komendy()

    def _ma_zdarzenie_do(self, czas: float) -> bool:
        with self._kolejka.mutex:
            return bool(self._kolejka.queue) and self._kolejka.queue[0][0] <= czas + 1e-9

    def _sprawdz_konsumenta(self) -> None:
        identyfikator = get_ident()
        with self._konsument_lock:
            if self._konsument_id is None:
                self._konsument_id = identyfikator
            elif self._konsument_id != identyfikator:
                raise RuntimeError("SterownikDzialka ma dokładnie jednego konsumenta zdarzeń.")

    def _przesun_do(self, czas: float) -> None:
        if czas > self.czas + 1e-12:
            self._komendy.extend(self.planista.krok(czas - self.czas))

    def pobierz_komendy(self) -> tuple[KomendaStrzalu, ...]:
        komendy = tuple(self._komendy)
        self._komendy.clear()
        return komendy

    def _migawka(self, komendy: tuple[KomendaStrzalu, ...] = ()) -> AktualizacjaDzialka:
        return AktualizacjaDzialka(
            self.czas, self.planista.stan_dzialka(), self.planista.decyzja, komendy
        )
