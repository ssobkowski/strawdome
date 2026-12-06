"""Integracja pipeline obserwacji z planistą działka."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from strawdome.classification.classifier import load_model, make_dataset, train
from strawdome.dzialko import Dzialko, SterownikDzialka, UproszczonyModelPocisku
from strawdome.pipeline import Track, track_scenario
from strawdome.pipeline_adapter import przygotuj_pakiet_prognoz
from strawdome.radar import RadarConfig
from strawdome.scenario import ScenarioConfig, generate_scenario


def _model(sciezka: Path | None):
    if sciezka is not None:
        return load_model(sciezka)
    return train(*make_dataset(20, np.random.default_rng(5), n_jobs=1))


def _wiersze_obserwacji(scenario, tracks: dict[int, Track]) -> list[dict[str, Any]]:
    wiersze: list[dict[str, Any]] = []
    for rekord in scenario.threats:
        track = tracks.get(rekord.target_id)
        wiersz: dict[str, Any] = {
            "typ": "obserwacja",
            "id_obiektu": rekord.target_id,
            "status_sledzenia": "tracked" if track is not None else "not_tracked",
        }
        if track is not None:
            ostatnia = track.predictions[-1]
            blad = ostatnia.impact_point[:2] - rekord.trajectory.impact_point[:2]
            wiersz.update(
                klasa_przewidywana=track.kind,
                liczba_pomiarow=len(track.measurements),
                liczba_prognoz=len(track.predictions),
                blad_ostatniej_prognozy_m=float(np.linalg.norm(blad)),
                blad_czasu_ostatniej_prognozy_s=abs(
                    ostatnia.impact_time - rekord.trajectory.impact_time
                ),
            )
        wiersze.append(wiersz)
    return wiersze


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--radar-seed", type=int, default=4)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path, default=Path("out/dzialko/pipeline.jsonl"))
    parser.add_argument("--min-obiektow", type=int, default=3)
    args = parser.parse_args()
    if args.min_obiektow < 1:
        parser.error("--min-obiektow musi być dodatnie")

    scenario = generate_scenario(
        0,
        np.random.default_rng(args.seed),
        config=ScenarioConfig(salvo_size=(args.min_obiektow, args.min_obiektow)),
    )
    tracks = track_scenario(
        scenario,
        _model(args.model),
        np.random.default_rng(args.radar_seed),
        RadarConfig(),
    )
    pakiet = przygotuj_pakiet_prognoz(scenario, tracks)
    prognozy = pakiet.prognozy
    sterownik = SterownikDzialka(
        Dzialko(), UproszczonyModelPocisku(predkosc_wylotowa=900.0, czas_lotu_max=60.0)
    )
    sterownik.opublikuj_prognozy(pakiet.czas, prognozy)
    komendy = list(sterownik.krok_do(pakiet.czas))
    if scenario.threats:
        koniec = max(r.trajectory.impact_time for r in scenario.threats)
        komendy.extend(sterownik.krok_do(koniec))

    wiersze = _wiersze_obserwacji(scenario, tracks)
    wiersze.extend({"typ": "komenda_strzalu", **asdict(komenda)} for komenda in komendy)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as output:
        for wiersz in wiersze:
            output.write(json.dumps(wiersz, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"Zapisano {len(wiersze)} zdarzeń do {args.out}")


if __name__ == "__main__":
    main()
