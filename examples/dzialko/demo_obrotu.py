import csv
from pathlib import Path

from strawdome.dzialko import ModelObrotu


def main() -> None:
    model = ModelObrotu(kat_poczatkowy=0.0, predkosc_obrotu=30.0)

    dt = 0.05
    czas_symulacji = 10.0
    liczba_krokow = round(czas_symulacji / dt)

    czasy = []
    katy_zadane = []
    katy_rzeczywiste = []

    # Wartości zadane wybieramy ręcznie, aby pokazać działanie napędu.
    for numer_kroku in range(liczba_krokow + 1):
        czas = numer_kroku * dt

        if czas < 1.0:
            kat_zadany = 0.0
        elif czas < 5.0:
            kat_zadany = 90.0
        else:
            kat_zadany = -30.0

        model.ustaw_kat_zadany(kat_zadany)

        # Zapisujemy stan w danej chwili, a potem obliczamy następny.
        czasy.append(czas)
        katy_zadane.append(model.kat_zadany)
        katy_rzeczywiste.append(model.kat)

        if numer_kroku < liczba_krokow:
            model.krok(dt)

    folder_wynikow = Path(__file__).resolve().parents[2] / "out" / "dzialko"
    folder_wynikow.mkdir(parents=True, exist_ok=True)
    plik_csv = folder_wynikow / "obrot.csv"

    with plik_csv.open("w", newline="", encoding="utf-8") as plik:
        zapis = csv.writer(plik, delimiter=";")
        zapis.writerow(["czas_s", "kat_zadany_stopnie", "kat_rzeczywisty_stopnie"])
        zapis.writerows(zip(czasy, katy_zadane, katy_rzeczywiste, strict=True))

    print(f"Zapisano pomiary: {plik_csv}")
    print(f"Końcowy kąt: {model.kat:.1f} stopni")

    # Matplotlib jest już wymieniony w zależnościach projektu strawdome.
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Brak matplotlib. Pomiary są dostępne w CSV.")
        print("Uruchom demo w środowisku strawdome, aby zobaczyć wykres.")
        return

    plt.plot(czasy, katy_zadane, "--", label="Kąt zadany")
    plt.plot(czasy, katy_rzeczywiste, label="Kąt rzeczywisty")
    plt.xlabel("Czas [s]")
    plt.ylabel("Kąt [stopnie]")
    plt.title("Model jednej osi obrotu — prędkość 30 stopni/s")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(folder_wynikow / "obrot.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
