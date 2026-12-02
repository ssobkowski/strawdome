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
- przyjmuje `WynikStrzalu` i po trafieniu oznacza cel jako zneutralizowany oraz
  usuwa go z aktywnego planu, a po chybieniu może zaplanować ponowienie.

Produkcyjny punkt wejścia stanowi `SterownikDzialka`. Przyjmuje gotowe
`PrognozaCelu` przez `przetworz_prognozy()` albo przez thread-safe kolejkę
`opublikuj_prognozy()` / `przetworz_zdarzenia_do()`. Nie przyjmuje skanów
radaru, nie uruchamia klasyfikatora ani predyktora. `SterownikObrony` pozostaje
adapterem demonstracyjnym starego przepływu radarowego.

`KomendaStrzalu` zawiera identyfikatory działka, celu i strzału, czas,
pozycję wylotową, prędkość początkową, kąty oraz przewidywany punkt i czas
przechwycenia.

## Uruchomienie kompletnego przykładu

Z katalogu głównego projektu wykonaj:

```powershell
uv run python examples/demo_integracja.py
```

Skrypt generuje scenariusz wielocelowy, uruchamia radar, klasyfikację,
predykcję, planistę i lokalny model kolizji. Na końcu wypisuje liczbę strzałów,
trafień i chybień, a pełną telemetrię zapisuje domyślnie w
`out/dzialko/przebieg-integracji.jsonl`. Inny powtarzalny przebieg można
uzyskać przez parametry `--seed` i `--radar-seed`.

## Jak trafienie jest sprawdzane lokalnie

Demonstracja `uruchom_lokalna_symulacje()` korzysta z uproszczonego modelu
pocisku i porównuje jego trajektorię z prawdziwą trajektorią celu dostępną
w wygenerowanym scenariuszu. Na tej podstawie tworzy `WynikStrzalu`, który
wraca do planisty. Mechanizm ten służy do testów i pozwala uruchomić cały
przepływ bez zewnętrznego modelu fizycznego.

W demonstracji parametry planowania pochodzą z jednego
`UproszczonyModelPocisku`, który jest przekazany do planisty. Lokalny backend
kolizji odczytuje prędkość początkową bezpośrednio z `KomendaStrzalu`; nie
utrzymuje osobnej prędkości tego samego pocisku.

Nie należy rozstrzygać rzeczywistego trafienia przez porównanie pocisku tylko
z trajektorią przewidywaną. Taki wynik oznaczałby jedynie przewidywane, a nie
faktyczne trafienie.

## Czego brakuje do docelowego porównania

Trzeba ustalić, który moduł jest autorytatywnym źródłem wyniku kolizji:

1. **Model fizyczny kolegi** — otrzymuje `KomendaStrzalu`, symuluje pocisk i
   zwraca `WynikStrzalu`. Jest to zalecany wariant, jeżeli kolega odpowiada za
   fizykę pocisku.
2. **Moduł działka** — sam symuluje pocisk i kolizję, ale musi otrzymywać
   rzeczywiste stany lub trajektorię celu. Model kolegi może wtedy jedynie
   wizualizować wynik.

Do połączenia trzeba również uzgodnić:

- wspólny zegar symulacji,
- układ współrzędnych i jednostki,
- fizyczne parametry pocisku,
- promień lub regułę neutralizacji,
- sposób usunięcia zneutralizowanego celu z modelu fizycznego,
- przekazanie `WynikStrzalu` do `PlanistaObrony.zglos_wynik()`.

Wynik musi wskazywać ten sam `strzal_id` i `cel_id` co komenda oraz nie może
poprzedzać strzału. Sterownik produkcyjny porządkuje zdarzenia po czasie;
integrator publikuje wynik przez `SterownikDzialka.opublikuj_wynik()` i wywołuje
`przetworz_zdarzenia_do(wynik.czas)`.

Domyślny `UproszczonyModelPocisku` używa stałej prędkości. Złożony model może
dodatkowo udostępnić metodę `wyznacz_celowanie(...)`, zwracającą `Celowanie`
z własnym `predkosc_poczatkowa`; wtedy planista użyje solvera opartego na
propagatorze modelu zamiast uproszczonego wzoru.

Planista nie wymaga przebudowy niezależnie od wybranego wariantu. Zmienia się
jedynie backend odpowiedzialny za fizykę i utworzenie `WynikStrzalu`.
