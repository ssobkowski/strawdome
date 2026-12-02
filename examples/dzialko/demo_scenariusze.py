"""Porównaj dwa sposoby celowania na scenariuszach z generatora Szymona."""

import numpy as np

from strawdome.dzialko import (
    Dzialko,
    ParametryPocisku,
    lot_pocisku,
    sprawdz_trafienie,
    wyznacz_celowanie,
)
from strawdome.scenario import generate_dataset


def proba(tor_celu, pozycja_dzialka, czas_strzalu, azymut, kat_lufy, cel_id, parametry):
    dzialko = Dzialko(pozycja=pozycja_dzialka)
    dzialko.ustaw_katy(azymut, kat_lufy)
    dzialko.krok(czas_strzalu)
    strzal = dzialko.strzel_do(cel_id)
    if strzal is None:
        return None
    pocisk = lot_pocisku(strzal, parametry)
    return sprawdz_trafienie(
        pocisk, tor_celu, promien_celu=0.5, promien_pocisku=parametry.srednica / 2
    )


def main() -> None:
    scenariusze = generate_dataset(3, seed=3)
    parametry = ParametryPocisku(predkosc=500.0, dt=0.05, czas_max=30.0)
    print("Porównanie na trajektoriach z generatora Szymona")
    print("Wariant wzorcowy zna pełny tor celu; to nie jest prognoza radaru ani AI.")

    for scenariusz in scenariusze:
        print(f"\nScenariusz {scenariusz.scenario_id}:")
        for rekord in scenariusz.threats:
            if rekord.hit_zone is None:
                print(f"  cel #{rekord.target_id} ({rekord.threat.kind}): poza strefą, bez strzału")
                continue

            strefa = next(z for z in scenariusz.config.zones if z.name == rekord.hit_zone)
            pozycja_dzialka = (strefa.center[0], strefa.center[1], 0.0)
            tor = rekord.trajectory
            czas_strzalu = max(float(tor.t[0]) + 5.0, tor.impact_time - 15.0)
            celowanie = wyznacz_celowanie(
                tor, czas_strzalu, pozycja_dzialka, parametry.predkosc, parametry.czas_max
            )
            if celowanie is None:
                print(
                    f"  cel #{rekord.target_id} ({rekord.threat.kind}): brak rozwiązania celowania"
                )
                continue

            wzorcowy = proba(
                tor,
                pozycja_dzialka,
                czas_strzalu,
                celowanie.azymut,
                celowanie.kat_lufy,
                rekord.target_id,
                parametry,
            )
            # Dla porównania kierujemy lufę na obecną pozycję ruchomego celu.
            punkt_teraz = tor.sample(np.array([czas_strzalu]))[0, :3]
            na_wprost = Dzialko(pozycja=pozycja_dzialka)
            na_wprost.ustaw_cel_na_punkt(tuple(float(x) for x in punkt_teraz))
            bez_wyprzedzenia = proba(
                tor,
                pozycja_dzialka,
                czas_strzalu,
                na_wprost.azymut.kat_zadany,
                na_wprost.kat_lufy.kat_zadany,
                rekord.target_id,
                parametry,
            )
            if wzorcowy is None or bez_wyprzedzenia is None:
                print(f"  cel #{rekord.target_id}: działko nie zdążyło się obrócić")
                continue
            print(
                f"  cel #{rekord.target_id} ({rekord.threat.kind}, {rekord.hit_zone}): "
                f"wzorcowo={wzorcowy.trafiony} ({wzorcowy.odleglosc_min:.1f} m), "
                f"na obecną pozycję={bez_wyprzedzenia.trafiony} "
                f"({bez_wyprzedzenia.odleglosc_min:.1f} m)"
            )


if __name__ == "__main__":
    main()
