"""Neutralny kontrakt modelu własnego pocisku.

Moduł działka opisuje wykonalność przechwycenia na podstawie tego kontraktu.
Model fizyczny nie wybiera celu i nie podejmuje decyzji taktycznych.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from strawdome.physics import Trajectory

from .celowanie import Celowanie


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
class UproszczonyModelPocisku:
    """Testowa balistyka: stała prędkość i grawitacja."""

    predkosc_wylotowa: float = 500.0
    czas_lotu_max: float = 30.0
    typ: str = "interceptor"

    def __post_init__(self) -> None:
        if not math.isfinite(self.predkosc_wylotowa) or self.predkosc_wylotowa <= 0:
            raise ValueError("Prędkość wylotowa musi być skończona i dodatnia.")
        if not math.isfinite(self.czas_lotu_max) or self.czas_lotu_max <= 0:
            raise ValueError("Maksymalny czas lotu musi być skończony i dodatni.")
        if not isinstance(self.typ, str) or not self.typ.strip():
            raise ValueError("Typ pocisku nie może być pusty.")
