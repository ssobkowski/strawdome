import math

import pytest

from strawdome.dzialko.dzialko import Dzialko


def test_obrot_i_celowanie_na_punkt() -> None:
    dzialko = Dzialko()
    dzialko.ustaw_cel_na_punkt((1000.0, 0.0, 1000.0))
    assert dzialko.azymut.kat_zadany == 90.0
    assert dzialko.kat_lufy.kat_zadany == 45.0
    assert not dzialko.moze_strzelic()
    dzialko.krok(3.0)
    assert dzialko.cel_osiagniety()
    assert dzialko.moze_strzelic()


def test_amunicja_odstep_i_przeladowanie() -> None:
    dzialko = Dzialko(pojemnosc_magazynka=2, odstep_miedzy_strzalami=2.0, czas_przeladowania=5.0)
    assert dzialko.strzel()
    assert not dzialko.strzel()
    dzialko.krok(2.0)
    assert dzialko.strzel()
    assert dzialko.amunicja == 0
    assert not dzialko.moze_strzelic()
    assert dzialko.stan().czas_do_gotowosci == 5.0
    dzialko.krok(4.9)
    assert not dzialko.moze_strzelic()
    assert dzialko.stan().czas_do_gotowosci == pytest.approx(0.1)
    dzialko.krok(0.1)
    assert dzialko.amunicja == 2
    assert dzialko.moze_strzelic()


def test_nieprawidlowy_cel_i_czas() -> None:
    dzialko = Dzialko()
    with pytest.raises(ValueError):
        dzialko.ustaw_cel_na_punkt((0.0, 0.0, -1.0))
    with pytest.raises(ValueError):
        dzialko.ustaw_katy(0.0, math.nan)
    with pytest.raises(ValueError):
        dzialko.krok(0.0)


def test_stan_i_zapis_strzalu_dla_przyszlego_agenta() -> None:
    dzialko = Dzialko()
    dzialko.ustaw_katy(90.0, 40.0)
    stan = dzialko.stan()
    assert stan.azymut_zadany == 90.0
    assert stan.kat_lufy_zadany == 40.0
    assert stan.czas_do_gotowosci == 3.0
    assert not stan.gotowe
    assert dzialko.strzel_do(7) is None

    dzialko.krok(3.0)
    strzal = dzialko.strzel_do(7)
    assert strzal is not None
    assert strzal.cel_id == 7
    assert strzal.czas == 3.0
    assert strzal.azymut == 90.0
    assert strzal.kat_lufy == 40.0
    assert dzialko.stan().czas_do_gotowosci == 2.0
    assert dzialko.strzel_do(7) is None


def test_przeladowanie_bez_czekania() -> None:
    dzialko = Dzialko(pojemnosc_magazynka=1, czas_przeladowania=0.0)
    assert dzialko.strzel_do(0) is not None
    assert dzialko.amunicja == 1
    assert dzialko.stan().czas_do_gotowosci == 2.0


def test_azymut_przechodzi_najkrotsza_droga_przez_granice() -> None:
    dzialko = Dzialko(predkosc_azymutu=10.0)
    dzialko.ustaw_katy(170.0, 0.0)
    dzialko.krok(17.0)

    dzialko.ustaw_katy(-170.0, 0.0)

    assert dzialko.czas_obrotu_do(-170.0, 0.0) == pytest.approx(2.0)
    dzialko.krok(1.0)
    assert abs(dzialko.azymut.kat) == pytest.approx(180.0)
    dzialko.krok(1.0)
    assert dzialko.azymut.kat == pytest.approx(-170.0)


def test_strzal_nie_moze_zostac_przypisany_do_innego_celu_niz_ustawiony() -> None:
    dzialko = Dzialko()
    dzialko.ustaw_cel(7, 0.0, 0.0)

    with pytest.raises(ValueError, match="innego celu"):
        dzialko.strzel_do(8)
