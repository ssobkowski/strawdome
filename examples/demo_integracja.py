"""Uruchom kompletny lokalny przepływ wielu celów i zapisz telemetrię JSONL."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from strawdome.classification.classifier import (
    load_model,
    make_dataset,
    save_model,
    train,
)
from strawdome.dzialko import (
    Dzialko,
    KonfiguracjaIntegracji,
    KonfiguracjaLokalnejFizyki,
    KonfiguracjaPlanisty,
    UproszczonyModelPocisku,
    uruchom_lokalna_symulacje,
    zapisz_przebieg_jsonl,
)
from strawdome.radar import RadarConfig
from strawdome.scenario import ScenarioConfig, generate_scenario


def _model(sciezka: Path, liczba_probek: int):
    if sciezka.exists():
        print(f"Wczytano klasyfikator: {sciezka}")
        return load_model(sciezka)
    print(f"Brak {sciezka}; uczę lokalny model demonstracyjny...")
    cechy, etykiety = make_dataset(
        liczba_probek,
        np.random.default_rng(2026),
        n_jobs=1,
    )
    model = train(cechy, etykiety)
    save_model(model, sciezka)
    print(f"Zapisano klasyfikator: {sciezka}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--radar-seed", type=int, default=18)
    parser.add_argument("--model", type=Path, default=Path("models/classifier.joblib"))
    parser.add_argument("--train-samples", type=int, default=20)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("out/dzialko/przebieg-integracji.jsonl"),
    )
    args = parser.parse_args()

    model = _model(args.model, args.train_samples)
    scenario = generate_scenario(
        0,
        np.random.default_rng(args.seed),
        ScenarioConfig(salvo_size=(4, 7), p_aim_at_zone=0.8),
    )
    przebieg = uruchom_lokalna_symulacje(
        scenario,
        model,
        np.random.default_rng(args.radar_seed),
        radar_config=RadarConfig(
            scan_period=0.5,
            position_std=20.0,
            max_range=45_000.0,
            detection_probability=0.95,
            edge_detection_probability=0.75,
        ),
        dzialko=Dzialko(
            pojemnosc_magazynka=4,
            predkosc_azymutu=45.0,
            predkosc_kata_lufy=30.0,
            odstep_miedzy_strzalami=1.5,
            czas_przeladowania=5.0,
        ),
        konfiguracja_planisty=KonfiguracjaPlanisty(
            predkosc_pocisku=900.0,
            czas_lotu_max=60.0,
            wagi_klas={
                "mortar": 1.0,
                "rocket_short": 2.0,
                "rocket_long": 3.0,
                "drone": 1.5,
                "cruise_missile": 4.0,
            },
        ),
        konfiguracja_integracji=KonfiguracjaIntegracji(
            wartosci_stref={"city": 10.0, "town_north": 5.0, "airbase": 12.0},
            timeout_sledzenia=3.0,
        ),
        konfiguracja_fizyki=KonfiguracjaLokalnejFizyki(
            promien_neutralizacji=30.0,
        ),
        model_pocisku=UproszczonyModelPocisku(
            predkosc_wylotowa=900.0,
            czas_lotu_max=60.0,
            typ="interceptor",
        ),
    )
    zapisz_przebieg_jsonl(przebieg, args.output)

    wyniki_po_celu = {wynik.cel_id: wynik.status.value for wynik in przebieg.wyniki}
    print(f"\n{'id':>3} {'klasa':>15} {'strefa':>12} {'wynik':>10}")
    for rekord in scenario.threats:
        print(
            f"{rekord.target_id:>3} {rekord.threat.kind:>15} "
            f"{rekord.hit_zone!s:>12} {wyniki_po_celu.get(rekord.target_id, '-'):>10}"
        )
    print(
        f"\nStrzały: {len(przebieg.komendy)}, trafienia: {przebieg.trafienia}, "
        f"chybienia: {przebieg.chybienia}"
    )
    print(f"Zneutralizowane cele: {list(przebieg.zneutralizowane)}")
    print(f"Niezneutralizowane zagrożenia: {list(przebieg.niezneutralizowane_zagrozenia)}")
    print(f"Telemetria: {args.output.resolve()}")


if __name__ == "__main__":
    main()
