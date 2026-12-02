# Moduł działka

Moduł odpowiada za wybór i kolejność neutralizacji wielu celów na podstawie
predykcji, sterowanie uproszczonym działkiem oraz przygotowanie komendy strzału.

## Co obecnie robi

- przyjmuje prognozy torów, klasę celu i ocenę możliwych strat,
- wybiera cele zagrażające chronionym strefom,
- planuje kolejność ostrzału z uwzględnieniem czasu i dostępnej amunicji,
- oblicza kierunek, kąt lufy i przewidywany punkt przechwycenia,
- symuluje obrót, odstęp między strzałami i przeładowanie,
- wystawia `StanDzialka`, `DecyzjaPlanisty` i `KomendaStrzalu`,
- po wygenerowaniu komendy oznacza cel jako ostrzelany i nie planuje drugiego
  strzału do tego samego celu w tej wersji.

Produkcyjny punkt wejścia stanowi `SterownikDzialka`. Przyjmuje gotowe
`PrognozaCelu` przez `przetworz_prognozy()` albo przez thread-safe kolejkę
`opublikuj_prognozy()` / `przetworz_zdarzenia_do()`. Nie przyjmuje skanów
radaru, nie uruchamia klasyfikatora ani predyktora. `SterownikObrony` nie jest
już potrzebny w głównym przykładzie; integrację radar → predykcja
realizuje wspólny `pipeline.track_scenario()`. Publiczny adapter
`strawdome.pipeline_adapter.przygotuj_pakiet_prognoz()` zamienia wynik pipeline
na pakiet `PrognozaCelu` dla sterownika.

`KomendaStrzalu` zawiera identyfikatory działka, celu i strzału, czas,
pozycję wylotową, prędkość początkową, kąty oraz przewidywany punkt i czas
przechwycenia.

## Uruchomienie kompletnego przykładu

Z katalogu głównego projektu wykonaj:

```powershell
uv run python examples/demo_integracja.py
```

Skrypt generuje scenariusz wielocelowy, uruchamia wspólny pipeline radaru,
klasyfikacji, EKF i predykcji, a następnie przekazuje gotowe prognozy do
planisty działka. Telemetrię obserwacji i komend zapisuje domyślnie w
`out/dzialko/pipeline.jsonl`. Inny powtarzalny przebieg można
uzyskać przez parametry `--seed` i `--radar-seed`.

## Jak trafienie jest sprawdzane lokalnie

Główny przykład planuje komendy, ale nie rozstrzyga trafienia. Rzeczywisty
model fizyczny powinien przyjąć `KomendaStrzalu` i zwrócić `WynikStrzalu`.
Uproszczony model pocisku pozostaje dostępny do testów solvera celowania.

W demonstracji parametry planowania pochodzą z jednego
`UproszczonyModelPocisku`, który jest przekazany do planisty. Lokalny backend
kolizji odczytuje prędkość początkową bezpośrednio z `KomendaStrzalu`; nie
utrzymuje osobnej prędkości tego samego pocisku.

Nie należy rozstrzygać rzeczywistego trafienia przez porównanie pocisku tylko
z trajektorią przewidywaną. Taki wynik oznaczałby jedynie przewidywane, a nie
faktyczne trafienie.

## Integracja z modelem fizycznym

Model fizyczny otrzymuje `KomendaStrzalu` i może niezależnie symulować pocisk.
Wersja 1 działka nie czeka na `WynikStrzalu` i nie planuje ponowień; wynik
symulacji może zostać dodany w późniejszym rozszerzeniu.

Domyślny `UproszczonyModelPocisku` używa stałej prędkości. Złożony model może
dodatkowo udostępnić metodę `wyznacz_celowanie(...)`, zwracającą `Celowanie`
z własnym `predkosc_poczatkowa`; wtedy planista użyje solvera opartego na
propagatorze modelu zamiast uproszczonego wzoru.

Planista nie wymaga przebudowy niezależnie od wybranego wariantu. Zmienia się
jedynie backend odpowiedzialny za fizykę i utworzenie `WynikStrzalu`.
