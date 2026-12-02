"""Przykład działania opisany w README_STRZAL.md."""

import numpy as np

from strawdome.dzialko import Dzialko, ParametryPocisku, lot_pocisku, sprawdz_trafienie
from strawdome.physics import Trajectory


def main() -> None:
    dzialko = Dzialko()
    dzialko.ustaw_katy(90.0, 45.0)
    dzialko.krok(3.0)
    strzal = dzialko.strzel_do(cel_id=7)
    assert strzal is not None

    parametry = ParametryPocisku()
    pocisk = lot_pocisku(strzal, parametry)

    # Kontrolowany przykład: obiekt porusza się z południa na północ
    # i po dwóch sekundach przecina tor pocisku.
    czas_spotkania = strzal.czas + 2.0
    punkt_spotkania = pocisk.sample(np.array([czas_spotkania]))[0, :3]
    czasy = np.array([strzal.czas, czas_spotkania, czas_spotkania + 2.0])
    przesuniecie = np.array([0.0, 20.0, 0.0])
    pozycje = np.array(
        [
            punkt_spotkania - przesuniecie,
            punkt_spotkania,
            punkt_spotkania + przesuniecie,
        ]
    )
    predkosci = np.tile([0.0, 10.0, 0.0], (3, 1))
    cel = Trajectory(czasy, np.column_stack((pozycje, predkosci)))

    promien_celu = 0.5  # m; przykładowy rozmiar celu w tej demonstracji
    promien_pocisku = parametry.srednica / 2
    wynik = sprawdz_trafienie(
        pocisk, cel, promien_celu=promien_celu, promien_pocisku=promien_pocisku
    )
    print(f"Strzał do celu #{strzal.cel_id} w chwili t={strzal.czas:.1f} s")
    print(f"Zderzenie, gdy odległość <= {promien_celu + promien_pocisku:.3f} m")
    print(f"Najmniejsza odległość: {wynik.odleglosc_min:.2f} m")
    print(f"Czas największego zbliżenia: {wynik.czas_najblizszy:.2f} s")
    print("Trafienie:", wynik.trafiony)


if __name__ == "__main__":
    main()
