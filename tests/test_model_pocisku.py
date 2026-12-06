"""Test wymiany solvera balistycznego bez zmiany sterownika."""

from __future__ import annotations

import math

import numpy as np

from strawdome.dzialko import (
    Celowanie,
    Dzialko,
    ModelPociskuZSolverem,
    PlanistaObrony,
    PrognozaCelu,
)
from strawdome.physics import Trajectory


class ModelZWlasnymSolverem:
    typ = "kolegi-pocisk"
    predkosc_wylotowa = 1.0
    czas_lotu_max = 10.0

    def wyznacz_celowanie(self, tor_celu, czas_strzalu, pozycja_dzialka, czas_lotu_max):
        del tor_celu, pozycja_dzialka, czas_lotu_max
        return Celowanie(
            azymut=0.0,
            kat_lufy=45.0,
            czas_spotkania=czas_strzalu + 1.0,
            predkosc_poczatkowa=(11.0, 22.0, 33.0),
        )


def test_wlasny_solver_modelu_wplywa_na_komende() -> None:
    model: ModelPociskuZSolverem = ModelZWlasnymSolverem()
    stan = np.array([100.0, 0.0, 100.0, 0.0, 0.0, 0.0])
    prognoza = PrognozaCelu(
        cel_id=1,
        klasa="rocket_short",
        tor=Trajectory(np.array([0.0, 20.0]), np.vstack((stan, stan))),
        czas_otrzymania=0.0,
        strefa="city",
    )
    planista = PlanistaObrony(Dzialko(), model_pocisku=model)
    planista.aktualizuj_prognozy([prognoza])
    komenda = planista.krok(3.0)[0]

    assert komenda.typ_pocisku == "kolegi-pocisk"
    assert komenda.predkosc_poczatkowa == (11.0, 22.0, 33.0)
    assert math.isclose(komenda.przewidywany_czas_przechwycenia, komenda.czas + 1.0)
