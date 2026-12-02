"""Próby działka na prognozach Borysa i torach celów Szymona."""

import numpy as np

from strawdome.dzialko import (
    Dzialko,
    ParametryPocisku,
    lot_pocisku,
    sprawdz_trafienie,
    wyznacz_celowanie,
)
from strawdome.prediction.ekf import track_ekf
from strawdome.prediction.predictor import predict
from strawdome.radar import measure_trajectory
from strawdome.scenario import generate_dataset


def main() -> None:
    scenariusze = generate_dataset(3, seed=3)
    parametry = ParametryPocisku(predkosc=500.0, dt=0.05, czas_max=30.0)
    rodzaje_balistyczne = {"mortar", "rocket_short", "rocket_long"}

    print("Prognoza Borysa -> celowanie -> strzał -> wynik na torze Szymona")
    print("Czas obserwacji wybieramy względem prawdziwego upadku tylko na potrzeby testu.")

    for scenariusz in scenariusze:
        print(f"\nScenariusz {scenariusz.scenario_id}:")
        for rekord in scenariusz.threats:
            rodzaj = rekord.threat.kind
            if rodzaj not in rodzaje_balistyczne:
                print(
                    f"  cel #{rekord.target_id} ({rodzaj}): poza zakresem predyktora balistycznego"
                )
                continue

            tor = rekord.trajectory
            rng = np.random.default_rng(100 + 10 * scenariusz.scenario_id + rekord.target_id)
            pomiary = measure_trajectory(tor, rng)
            estymaty = list(track_ekf(pomiary))
            czas_obserwacji = max(float(tor.t[0]) + 5.0, tor.impact_time - 15.0)
            dostepne = [e for e in estymaty if e.t <= czas_obserwacji]
            if not dostepne:
                print(f"  cel #{rekord.target_id} ({rodzaj}): za mało pomiarów")
                continue

            estymata = dostepne[-1]
            prognoza = predict(estymata, scenariusz.config.zones)
            rzeczywista_strefa = rekord.hit_zone or "poza strefą"
            prognozowana_strefa = prognoza.zone or "poza strefą"
            naglowek = (
                f"  cel #{rekord.target_id} ({rodzaj}): "
                f"prognoza={prognozowana_strefa}, rzeczywiście={rzeczywista_strefa}"
            )
            if prognoza.zone is None:
                print(naglowek + ", bez strzału")
                continue

            strefa = next(z for z in scenariusz.config.zones if z.name == prognoza.zone)
            pozycja_dzialka = (strefa.center[0], strefa.center[1], 0.0)
            czas_strzalu = estymata.t + 6.0  # czas na obrót od położenia początkowego
            celowanie = wyznacz_celowanie(
                prognoza.path,
                czas_strzalu,
                pozycja_dzialka,
                parametry.predkosc,
                parametry.czas_max,
            )
            if celowanie is None:
                print(naglowek + ", brak rozwiązania celowania")
                continue

            dzialko = Dzialko(pozycja=pozycja_dzialka)
            dzialko.krok(estymata.t)
            dzialko.ustaw_katy(celowanie.azymut, celowanie.kat_lufy)
            dzialko.krok(6.0)
            strzal = dzialko.strzel_do(rekord.target_id)
            if strzal is None:
                print(naglowek + ", działko niegotowe")
                continue

            pocisk = lot_pocisku(strzal, parametry)
            wynik = sprawdz_trafienie(
                pocisk, tor, promien_celu=0.5, promien_pocisku=parametry.srednica / 2
            )
            print(
                naglowek + f", trafienie={wynik.trafiony}, "
                f"najmniejsza odległość={wynik.odleglosc_min:.1f} m"
            )


if __name__ == "__main__":
    main()
