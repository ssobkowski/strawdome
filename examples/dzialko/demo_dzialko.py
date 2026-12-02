"""Podstawowa demonstracja obrotu, strzałów i przeładowania."""

from strawdome.dzialko import Dzialko


def main() -> None:
    dzialko = Dzialko(pojemnosc_magazynka=2)
    dzialko.ustaw_cel_na_punkt((1000.0, 0.0, 1000.0))
    print("Cel: wschód, kąt podniesienia lufy 45°")

    for numer_kroku in range(7):
        print(
            f"t={dzialko.czas:.1f} s, azymut={dzialko.azymut.kat:.0f}°, "
            f"kąt podniesienia lufy={dzialko.kat_lufy.kat:.0f}°, "
            f"amunicja={dzialko.amunicja}, gotowe={dzialko.moze_strzelic()}"
        )
        if numer_kroku < 6:
            dzialko.krok(0.5)

    pierwszy = dzialko.strzel_do(cel_id=7)
    print(f"t={dzialko.czas:.1f} s, pierwszy strzał do celu #7:", pierwszy is not None)
    print("Od razu drugi:", dzialko.strzel_do(cel_id=7) is not None)
    dzialko.krok(2.0)
    print(f"t={dzialko.czas:.1f} s, drugi strzał:", dzialko.strzel_do(cel_id=7) is not None)
    print("Przeładowanie do t =", dzialko.koniec_przeladowania)
    dzialko.krok(5.0)
    print("Po przeładowaniu: amunicja =", dzialko.amunicja)


if __name__ == "__main__":
    main()
