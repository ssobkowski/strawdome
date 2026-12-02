"""Zapisuje pasywną telemetrię obserwacji kompletnego scenariusza do JSONL.

Przykład korzysta ze wspólnego, batchowego wejścia ``pipeline.track_scenario``.
Nie uruchamia planisty ani modułu działka.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from strawdome.classification.classifier import load_model, make_dataset, train
from strawdome.pipeline import track_scenario
from strawdome.radar import RadarConfig
from strawdome.scenario import ScenarioConfig, generate_scenario


def _model(sciezka: Path | None):
    if sciezka is not None:
        return load_model(sciezka)
    return train(*make_dataset(20, np.random.default_rng(5), n_jobs=1))


def _telemetria(scenario, tracks: dict[int, Any]) -> list[dict[str, Any]]:
    wiersze: list[dict[str, Any]] = []
    for rekord in scenario.threats:
        track = tracks.get(rekord.target_id)
        wiersz: dict[str, Any] = {
            "id_obiektu": rekord.target_id,
            "status_sledzenia": "tracked" if track is not None else "not_tracked",
            "klasa_rzeczywista": rekord.threat.kind,
        }
        if track is not None:
            ostatnia = track.predictions[-1]
            blad_punktu = ostatnia.impact_point[:2] - rekord.trajectory.impact_point[:2]
            wiersz.update(
                klasa_przewidywana=track.kind,
                prawdopodobienstwo_klasy=track.probabilities[track.kind],
                liczba_pomiarow=len(track.measurements),
                liczba_prognoz=len(track.predictions),
                blad_ostatniej_prognozy_m=float(np.linalg.norm(blad_punktu)),
                blad_czasu_ostatniej_prognozy_s=abs(
                    ostatnia.impact_time - rekord.trajectory.impact_time
                ),
                strefa_przewidywana=ostatnia.zone,
                strefa_rzeczywista=rekord.hit_zone,
            )
        wiersze.append(wiersz)
    return wiersze


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--radar-seed", type=int, default=4)
    parser.add_argument("--model", type=Path, help="Opcjonalny plik klasyfikatora")
    parser.add_argument("--out", type=Path, default=Path("out/obserwacja.jsonl"))
    parser.add_argument("--min-obiektow", type=int, default=3)
    args = parser.parse_args()
    if args.min_obiektow < 1:
        parser.error("--min-obiektow musi być dodatnie")

    model = _model(args.model)
    scenario = generate_scenario(
        0,
        np.random.default_rng(args.seed),
        config=ScenarioConfig(salvo_size=(args.min_obiektow, args.min_obiektow)),
    )
    tracks = track_scenario(
        scenario,
        model,
        np.random.default_rng(args.radar_seed),
        RadarConfig(),
    )
    wiersze = _telemetria(scenario, tracks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as output:
        for wiersz in wiersze:
            output.write(json.dumps(wiersz, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"Zapisano telemetrię dla {len(wiersze)} obiektów do {args.out}")


if __name__ == "__main__":
    main()
