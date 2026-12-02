"""Wielocelowy planista i komunikaty przeznaczone dla modelu fizycznego."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

import numpy as np

from strawdome.dzialko import (
    Dzialko,
    KonfiguracjaPlanisty,
    PlanistaObrony,
    PrognozaCelu,
)
from strawdome.physics import Trajectory


def prognoza(
    cel_id: int,
    klasa: str,
    punkt: tuple[float, float, float],
    wartosc_strat: float,
) -> PrognozaCelu:
    """Zbuduj prostą prognozę tylko na potrzeby demonstracji interfejsu."""
    czasy = np.array([0.0, 30.0])
    stan = np.array([*punkt, 0.0, 0.0, 0.0])
    return PrognozaCelu(
        cel_id=cel_id,
        klasa=klasa,
        tor=Trajectory(czasy, np.vstack((stan, stan))),
        czas_otrzymania=0.0,
        strefa="city",
        wartosc_strat=wartosc_strat,
    )


def wypisz(typ: str, obiekt: Any) -> None:
    print(json.dumps({"type": typ, **asdict(obiekt)}, ensure_ascii=False))


def main() -> None:
    planista = PlanistaObrony(
        Dzialko(dzialko_id=0, pojemnosc_magazynka=2),
        KonfiguracjaPlanisty(
            predkosc_pocisku=150.0,
            czas_lotu_max=15.0,
            wagi_klas={"rocket_long": 1.5, "rocket_short": 1.0, "mortar": 0.8},
        ),
    )
    decyzja = planista.aktualizuj_prognozy(
        [
            prognoza(10, "mortar", (-200.0, 300.0, 150.0), 2.0),
            prognoza(11, "rocket_short", (300.0, 100.0, 200.0), 5.0),
            prognoza(12, "rocket_long", (100.0, -250.0, 250.0), 8.0),
        ]
    )
    wypisz("planner_decision", decyzja)

    for _ in range(30):
        for komenda in planista.krok(0.5):
            wypisz("fire_command", komenda)
        wypisz("gun_state", planista.stan_dzialka())


if __name__ == "__main__":
    main()
