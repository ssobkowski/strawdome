from typing import Any, cast

import numpy as np
import pytest

from strawdome.dzialko import KomendaStrzalu, StatusWynikuStrzalu, WynikStrzalu


def _komenda(**zmiany: Any) -> KomendaStrzalu:
    dane: dict[str, Any] = {
        "strzal_id": 1,
        "dzialko_id": 0,
        "cel_id": 7,
        "czas": 2.0,
        "pozycja_wylotowa": (0.0, 0.0, 0.0),
        "predkosc_poczatkowa": (100.0, 0.0, 100.0),
        "azymut": 90.0,
        "kat_lufy": 45.0,
        "typ_pocisku": "interceptor",
        "przewidywany_czas_przechwycenia": 4.0,
        "przewidywany_punkt_przechwycenia": (200.0, 0.0, 180.0),
    }
    dane.update(zmiany)
    return KomendaStrzalu(**dane)


def test_komenda_normalizuje_numeryczne_wektory_do_krotek() -> None:
    komenda = _komenda(
        pozycja_wylotowa=np.array([1, 2, 3]),
        predkosc_poczatkowa=np.array([4.0, 5.0, 6.0]),
    )

    assert komenda.pozycja_wylotowa == (1.0, 2.0, 3.0)
    assert komenda.predkosc_poczatkowa == (4.0, 5.0, 6.0)


def test_komenda_odrzuca_przechwycenie_przed_strzalem() -> None:
    with pytest.raises(ValueError, match="nie może poprzedzać"):
        _komenda(przewidywany_czas_przechwycenia=1.0)


def test_wynik_normalizuje_status_i_waliduje_punkt() -> None:
    wynik = WynikStrzalu(
        1,
        7,
        4.0,
        cast(StatusWynikuStrzalu, "hit"),
        cast(tuple[float, float, float], np.zeros(3)),
    )

    assert wynik.status is StatusWynikuStrzalu.TRAFIENIE
    assert wynik.punkt == (0.0, 0.0, 0.0)

    with pytest.raises(ValueError, match="Punkt wyniku"):
        WynikStrzalu(1, 7, 4.0, StatusWynikuStrzalu.TRAFIENIE, (0.0, np.nan, 0.0))
