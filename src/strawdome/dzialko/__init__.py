"""Model działka, celowania i lotu pocisku."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .balistyka import ModelPocisku, ModelPociskuZSolverem, UproszczonyModelPocisku
from .celowanie import Celowanie, wyznacz_celowanie
from .dzialko import Dzialko, StanDzialka, StatusDzialka, Strzal
from .kontrakty import (
    DecyzjaPlanisty,
    KomendaStrzalu,
    OcenaCelu,
    PrognozaCelu,
    StatusWynikuStrzalu,
    WynikStrzalu,
)
from .model_obrotu import ModelObrotu
from .planista import KonfiguracjaPlanisty, PlanistaObrony
from .sterownik import (
    AktualizacjaDzialka,
    AktualizacjaPrognoz,
    SterownikDzialka,
    UsunieciePrognozy,
    ZdarzenieWyniku,
)
from .symulacja_strzalu import (
    ParametryPocisku,
    WynikTrafienia,
    lot_pocisku,
    sprawdz_trafienie,
)

if TYPE_CHECKING:
    from .integracja import (
        AktualizacjaObrony,
        KonfiguracjaIntegracji,
        KonfiguracjaLokalnejFizyki,
        PrzebiegObrony,
        StanSledzenia,
        SterownikObrony,
    )


_LEGACY_INTEGRATION_NAMES = {
    "AktualizacjaObrony",
    "KonfiguracjaIntegracji",
    "KonfiguracjaLokalnejFizyki",
    "PrzebiegObrony",
    "StanSledzenia",
    "SterownikObrony",
    "uruchom_lokalna_symulacje",
    "zapisz_przebieg_jsonl",
}


def __getattr__(name: str):
    """Ładuj adapter radarowy dopiero przy jawnym użyciu starego API."""
    if name in _LEGACY_INTEGRATION_NAMES:
        from . import integracja

        value = getattr(integracja, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "AktualizacjaDzialka",
    "AktualizacjaObrony",
    "AktualizacjaPrognoz",
    "Celowanie",
    "DecyzjaPlanisty",
    "Dzialko",
    "KomendaStrzalu",
    "KonfiguracjaIntegracji",
    "KonfiguracjaLokalnejFizyki",
    "KonfiguracjaPlanisty",
    "ModelObrotu",
    "ModelPocisku",
    "ModelPociskuZSolverem",
    "OcenaCelu",
    "ParametryPocisku",
    "PlanistaObrony",
    "PrognozaCelu",
    "PrzebiegObrony",
    "StanDzialka",
    "StanSledzenia",
    "StatusDzialka",
    "StatusWynikuStrzalu",
    "SterownikDzialka",
    "SterownikObrony",
    "Strzal",
    "UproszczonyModelPocisku",
    "UsunieciePrognozy",
    "WynikStrzalu",
    "WynikTrafienia",
    "ZdarzenieWyniku",
    "lot_pocisku",
    "sprawdz_trafienie",
    "uruchom_lokalna_symulacje",
    "wyznacz_celowanie",
    "zapisz_przebieg_jsonl",
]
