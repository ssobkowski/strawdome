"""Integracyjne testy zwalniania celu po wyniku pocisku."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from strawdome.dzialko import ModelMortarPocisku
from strawdome.pipeline import DefenseLoop, _obsluz_wynik_pocisku
from strawdome.scenario import ScenarioConfig, ScenarioSetup
from strawdome.world import HitEvent, World


class _Controller:
    def __init__(self) -> None:
        self.results = []

    def zarejestruj_wynik(self, result) -> None:
        self.results.append(result)


def _event(shot_id: int, target_id: int, hit: bool) -> HitEvent:
    return HitEvent(
        shot_id=shot_id,
        target_id=target_id,
        time=5.0,
        hit=hit,
        point=np.zeros(3),
        min_distance=1.0,
    )


def test_chybienie_zwalnia_pierwotny_cel_i_pozwala_na_nowe_sledzenie() -> None:
    controller = _Controller()
    engaged = {7}
    processed = set()
    mapping = {11: 7}

    _obsluz_wynik_pocisku(
        _event(11, 99, False),
        processed_events=processed,
        shot_to_target=mapping,
        engaged=engaged,
        removed=set(),
        controller=controller,
    )

    assert engaged == set()
    assert [result.cel_id for result in controller.results] == [7]
    assert 7 not in engaged


def test_trafienie_nie_zwalnia_celu_do_ponownego_planowania() -> None:
    controller = _Controller()
    engaged = {7}

    _obsluz_wynik_pocisku(
        _event(11, 99, True),
        processed_events=set(),
        shot_to_target={11: 7},
        engaged=engaged,
        removed=set(),
        controller=controller,
    )

    assert engaged == {7}
    assert len(controller.results) == 1


def test_powtorzony_i_nieznany_wynik_nie_powoduja_drugiego_przetworzenia() -> None:
    controller = _Controller()
    engaged = {7}
    processed = set()
    mapping = {11: 7}

    for event in (_event(11, 7, False), _event(11, 7, False), _event(99, 7, False)):
        _obsluz_wynik_pocisku(
            event,
            processed_events=processed,
            shot_to_target=mapping,
            engaged=engaged,
            removed=set(),
            controller=controller,
        )

    assert len(controller.results) == 1
    assert engaged == set()


def test_wiele_zdarzen_w_jednym_kroku_zwalnia_tylko_chybione_cele() -> None:
    controller = _Controller()
    engaged = {7, 8}
    processed = set()
    mapping = {11: 7, 12: 8}

    for event in (_event(11, 7, False), _event(12, 8, True)):
        _obsluz_wynik_pocisku(
            event,
            processed_events=processed,
            shot_to_target=mapping,
            engaged=engaged,
            removed=set(),
            controller=controller,
        )

    assert engaged == {8}
    assert {result.cel_id for result in controller.results} == {7, 8}


def test_pozny_wynik_po_usunieciu_celu_nie_trafia_do_sterownika() -> None:
    controller = _Controller()
    engaged = {7}
    mapping = {11: 7}

    _obsluz_wynik_pocisku(
        _event(11, 99, False),
        processed_events=set(),
        shot_to_target=mapping,
        engaged=engaged,
        removed={7},
        controller=controller,
    )

    assert controller.results == []
    assert engaged == set()
    assert mapping == {}


def test_petla_obrony_rozlicza_wyniki_podczas_kroku_i_po_ostatnim_kroku(monkeypatch) -> None:
    setup = ScenarioSetup(0, ScenarioConfig(), np.zeros(3), ())
    defense = DefenseLoop(setup, RandomForestClassifier())
    world = World()
    controller = _Controller()
    monkeypatch.setattr(defense.controller, "zarejestruj_wynik", controller.zarejestruj_wynik)

    assert isinstance(defense.controller.planista.model_pocisku, ModelMortarPocisku)
    defense._shot_to_target.update({11: 7, 12: 8})
    defense._engaged.update({7, 8})

    world.step(5.0)
    world.events.append(_event(11, 7, False))
    defense(world, world.snapshot())
    defense(world, world.snapshot())
    assert [result.cel_id for result in controller.results] == [7]

    world.events.append(_event(12, 8, True))
    defense.finish(world)
    defense.finish(world)
    assert [result.cel_id for result in controller.results] == [7, 8]
    assert defense._engaged == {8}
