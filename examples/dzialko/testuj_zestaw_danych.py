"""Uruchom planistę na gotowych scenariuszach z katalogu ``datasets``."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from strawdome.dzialko import (
    Dzialko,
    KonfiguracjaPlanisty,
    PlanistaObrony,
    PrognozaCelu,
    StatusWynikuStrzalu,
    WynikStrzalu,
)
from strawdome.physics import Trajectory

DATASETS = Path(__file__).with_name("datasets")


def _prognoza(dane: dict[str, Any]) -> PrognozaCelu:
    probki = np.asarray(dane["trajectory"], dtype=float)
    if probki.ndim != 2 or probki.shape[1] != 7 or len(probki) < 2:
        raise ValueError("trajectory musi mieć co najmniej dwa wiersze [t, x, y, z, vx, vy, vz]")
    return PrognozaCelu(
        cel_id=int(dane["target_id"]),
        klasa=str(dane["class"]),
        tor=Trajectory(probki[:, 0], probki[:, 1:]),
        czas_otrzymania=float(dane["received_at"]),
        strefa=dane.get("zone"),
        wartosc_strat=float(dane.get("loss_value", 1.0)),
        prawdopodobienstwo_zagrozenia=float(dane.get("threat_probability", 1.0)),
        prawdopodobienstwo_przechwycenia=float(dane.get("interception_probability", 1.0)),
    )


def _zapisz(rekordy: list[dict[str, Any]], sciezka: Path | None) -> None:
    if sciezka is None:
        return
    sciezka.parent.mkdir(parents=True, exist_ok=True)
    with sciezka.open("w", encoding="utf-8") as plik:
        for rekord in rekordy:
            plik.write(json.dumps(rekord, ensure_ascii=False) + "\n")


def uruchom_scenariusz(
    sciezka: Path,
    *,
    wyjscie: Path | None = None,
) -> dict[str, Any]:
    """Wykonaj jeden scenariusz i zwróć krótkie podsumowanie."""
    dane = json.loads(sciezka.read_text(encoding="utf-8"))
    dzialko = Dzialko(**dane["gun"])
    planista = PlanistaObrony(dzialko, KonfiguracjaPlanisty(**dane["planner"]))
    aktualizacje = deque(sorted(dane["updates"], key=lambda x: float(x["received_at"])))
    dt = float(dane.get("dt", 0.25))
    czas_konca = float(dane["duration"])

    wzorce_wynikow: dict[int, deque[str]] = defaultdict(deque)
    for cel_id, wyniki in dane.get("shot_results", {}).items():
        wzorce_wynikow[int(cel_id)].extend(str(wynik) for wynik in wyniki)
    oczekujace_wyniki: list[tuple[float, int, int, str]] = []
    rekordy: list[dict[str, Any]] = []
    komendy = []

    def rekord(typ: str, obiekt: Any) -> None:
        rekordy.append({"type": typ, **asdict(obiekt)})

    def przyjmij_aktualizacje() -> None:
        nowe = []
        while aktualizacje and float(aktualizacje[0]["received_at"]) <= dzialko.czas + 1e-9:
            nowe.append(_prognoza(aktualizacje.popleft()))
        if nowe:
            rekord("planner_decision", planista.aktualizuj_prognozy(nowe))

    def przyjmij_wyniki() -> None:
        pozostale = []
        for czas, strzal_id, cel_id, status in oczekujace_wyniki:
            if czas > dzialko.czas + 1e-9:
                pozostale.append((czas, strzal_id, cel_id, status))
                continue
            wynik = WynikStrzalu(
                strzal_id=strzal_id,
                cel_id=cel_id,
                czas=czas,
                status=StatusWynikuStrzalu(status),
            )
            rekord("shot_result", wynik)
            rekord("planner_decision", planista.zglos_wynik(wynik))
        oczekujace_wyniki[:] = pozostale

    while dzialko.czas < czas_konca - 1e-9:
        przyjmij_aktualizacje()
        przyjmij_wyniki()
        krok = min(dt, czas_konca - dzialko.czas)
        for komenda in planista.krok(krok):
            komendy.append(komenda)
            rekord("fire_command", komenda)
            wyniki_celu = wzorce_wynikow[komenda.cel_id]
            status = wyniki_celu.popleft() if wyniki_celu else "hit"
            oczekujace_wyniki.append(
                (
                    komenda.przewidywany_czas_przechwycenia,
                    komenda.strzal_id,
                    komenda.cel_id,
                    status,
                )
            )
        rekord("gun_state", planista.stan_dzialka())

    przyjmij_wyniki()
    _zapisz(rekordy, wyjscie)
    return {
        "scenario": dane["scenario_id"],
        "description": dane["description"],
        "shots": len(komendy),
        "shot_order": [komenda.cel_id for komenda in komendy],
        "active_shots_at_end": list(planista.aktywne_strzaly),
        "output": None if wyjscie is None else str(wyjscie),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", type=Path, help="Pliki JSON; domyślnie cały zestaw")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("out") / "dzialko" / "dataset_runs",
        help="Katalog komunikatów JSONL",
    )
    args = parser.parse_args()
    sciezki = args.datasets or sorted(DATASETS.glob("*.json"))
    if not sciezki:
        parser.error("Nie znaleziono scenariuszy testowych.")

    for sciezka in sciezki:
        wynik = uruchom_scenariusz(
            sciezka,
            wyjscie=args.out / f"{sciezka.stem}.jsonl",
        )
        print(json.dumps(wynik, ensure_ascii=False))


if __name__ == "__main__":
    main()
