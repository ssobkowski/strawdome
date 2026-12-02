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
- przyjmuje `WynikStrzalu` i po trafieniu usuwa cel, a po chybieniu może
  zaplanować ponowienie.

`KomendaStrzalu` zawiera identyfikatory działka, celu i strzału, czas,
pozycję wylotową, prędkość początkową, kąty oraz przewidywany punkt i czas
przechwycenia.

## Jak trafienie jest sprawdzane lokalnie

Demonstracja `uruchom_lokalna_symulacje()` korzysta z uproszczonego modelu
pocisku i porównuje jego trajektorię z prawdziwą trajektorią celu dostępną
w wygenerowanym scenariuszu. Na tej podstawie tworzy `WynikStrzalu`, który
wraca do planisty. Mechanizm ten służy do testów i pozwala uruchomić cały
przepływ bez zewnętrznego modelu fizycznego.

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

Planista nie wymaga przebudowy niezależnie od wybranego wariantu. Zmienia się
jedynie backend odpowiedzialny za fizykę i utworzenie `WynikStrzalu`.
