# Radar i integracja z EKF

Radar zamienia trajektorie z symulatora na zaszumione obserwacje. Commit `64085c7` dodał wspólne skany wielu obiektów, zasięg 3D i losowe pominięcia. Obecna wersja dodaje opcjonalną wykrywalność zależną od odległości i poziome pole widzenia. Oba rozszerzenia działają w `scan_scenario` i wpływają na to, kiedy pojawi się pomiar danego obiektu. Format pomiaru dla EKF pozostaje `Measurement(t, position)`.

## Jak działa radar

- [`scan_scenario`](src/strawdome/radar.py) przyjmuje cały scenariusz i zwraca skany chronologicznie. Zegar jest wspólny dla wszystkich obiektów, liczony od czasu `t = 0` scenariusza, domyślnie co 0,5 s. Wynik obejmuje skany od pierwszego startu do końca ostatniego lotu, bez skanu w chwili tego końca. Każdy obiekt może dać detekcję tylko w trakcie własnego lotu. Puste skany pozostają w strumieniu.
- `RadarConfig` przechowuje położenie radaru, maksymalny zasięg 3D, prawdopodobieństwa wykrycia i ustawienia sektora. Geometrię radar sprawdza na prawdziwej pozycji z symulatora. Po udanym wykryciu dodaje niezależny szum Gaussa do każdej osi, domyślnie o odchyleniu standardowym 20 m. Zaszumiona pozycja może wypaść poza sektor lub zasięg, mimo że obiekt przeszedł sprawdzenie geometrii.
- `RadarScan` ma czas `t` i krotkę `detections`. Każdy `RadarDetection` zawiera `target_id` przypisany przez symulator i `measurement` typu `Measurement(t, position)`. `position` to `[x, y, z]` w metrach, we wspólnym układzie ENU scenariusza. `target_id` jest lokalny dla scenariusza. Radar korzysta z gotowego przypisania pomiaru do obiektu.
- `measure_trajectory` pozostaje ścieżką dla jednej trajektorii i próbkuje od chwili startu obiektu. Korzysta z niej dotychczasowy `track_trajectory` z liniowym filtrem Kalmana ze Stone Soup. `scan_scenario` dostarcza surowe pomiary do EKF.
- [Przykład diagnostyczny](examples/radar_scenario.py) pokazuje skany z detekcją, pominięcia i chwile poza zasięgiem lub sektorem. Dla każdego obiektu podaje liczbę skanów w każdej kategorii, czas od startu do pierwszego wykrycia i najdłuższą przerwę między detekcjami. Wykres pokazuje też błąd 3D położenia względem symulatora.

Domyślna konfiguracja biblioteki ma nieograniczony zasięg, pełne 360° i stałą wykrywalność 100%. Przykład diagnostyczny celowo używa 12 km i stałej wykrywalności 85%. W domyślnym scenariuszu obiekty `#2` i `#3` zbliżają się do radaru na około 12,407 km i 12,997 km, więc przez cały lot są oznaczone jako `Out of range`. Przy zasięgu 100 km, pełnych 360° i wykrywalności 100% wszystkie pięć obiektów daje detekcję w każdym skanie przypadającym na ich lot.

```bash
uv run python examples/radar_scenario.py
uv run python examples/radar_scenario.py --max-range 100000 --detection-probability 1
```

## Nowe ustawienia skanowania

### Wykrywalność zależna od odległości

`detection_probability` określa bazową wykrywalność. Opcjonalne `edge_detection_probability` określa prawdopodobieństwo na granicy zasięgu. Pomiędzy radarem a granicą wykrywalność zmienia się liniowo z odległością 3D. Dla udziału odległości `f = odległość / max_range` prawdopodobieństwo wynosi `(1 - f) * detection_probability + f * edge_detection_probability`. Przy bazowej wykrywalności 90% i 50% na granicy obiekt w połowie zasięgu ma 70% szans na detekcję w danym skanie.

Tryb odległościowy wymaga skończonego `max_range` oraz wartości `edge_detection_probability` od zera do `detection_probability`, włącznie. Bez tej opcji wykrywalność jest stała dla obiektów w zasięgu i sektorze. Każdy kwalifikujący się obiekt przechodzi własne losowanie w każdym skanie. Prawdopodobieństwo wpływa na obecność pomiaru. Rozkład szumu położenia pozostaje stały w całym zasięgu.

### Poziome pole widzenia

`azimuth_center_deg` i `azimuth_width_deg` określają środek i pełną szerokość sektora. Szerokość musi być większa od zera i wynosić najwyżej 360°. Azymut jest liczony od północy zgodnie z ruchem wskazówek zegara, względem położenia radaru. Północ to 0°, a wschód 90°. Kierunki różniące się o 360° są równoważne. Sektor o środku 0° i szerokości 60° obejmuje azymuty od 330° przez 0° do 30° włącznie. Punkt o tych samych współrzędnych poziomych co radar przechodzi kryterium azymutu. Wysokość wpływa na odległość 3D, a sektor ogranicza wyłącznie kierunek w poziomie.

### Diagnostyka i uruchomienie

Wersja diagnostyczna i `scan_scenario` korzystają z tej samej funkcji `RadarConfig.coverage(position)`. Zwraca ona status geometrii oraz prawdopodobieństwo wykrycia dla prawdziwego położenia w układzie ENU. Dla obiektu w locie statusy na wykresie są rozłączne i sprawdzane w tej kolejności.

| Status | Co oznacza |
|---|---|
| `Out of range` | Odległość 3D przekracza limit. Ten status ma pierwszeństwo, jeśli obiekt również wypada poza sektor. |
| `Out of sector` | Obiekt jest w zasięgu, a jego azymut wypada poza sektorem. |
| `Missed` | Obiekt jest w zasięgu i sektorze, ale w tym skanie nie doszło do detekcji. |
| `Detected` | Jest detekcja i radar zwraca zaszumiony pomiar. |

Poniższy przykład używa limitu 12 km, spadku wykrywalności z 85% do 45% i sektora o szerokości 90° skierowanego na wschód.

```bash
uv run python examples/radar_scenario.py --max-range 12000 \
  --detection-probability 0.85 --edge-detection-probability 0.45 \
  --azimuth-center-deg 90 --azimuth-width-deg 90 --save radar.png
```

`--seed` steruje scenariuszem, a `--radar-seed` losowaniem detekcji i błędów położenia. Przy porównywaniu ustawień zachowaj obie wartości. Zmiana sektora lub wykrywalności może zmienić kolejność losowań w radarze, więc pojedyncze szumy w obu przebiegach nie muszą się pokrywać.

Przy domyślnych seedach obiekt `#1` w tym przykładzie dał 46 detekcji i 44 pominięcia. Obiekt `#4` miał 69 skanów poza zasięgiem i 65 w zasięgu, ale poza sektorem. To pokazuje różnicę między brakiem pokrycia a pominięciem obiektu w polu widzenia.

[Testy radaru](tests/test_radar.py) sprawdzają między innymi interpolację w 3D, obie granice sektora przecinającego północ, ustawienie radaru poza początkiem układu, skan z oboma rozszerzeniami, powtarzalność dla tego samego seeda i ścieżkę jednego obiektu.

## Co trzeba dostosować po stronie EKF

Zmiana dotyczy kodu wywołującego [`track_ekf`](src/strawdome/prediction/ekf.py). Sam filtr przetwarza jedną historię obiektu i oblicza odstępy na podstawie czasów pomiarów. Format wejścia jest taki sam dla każdego sektora i modelu wykrywania. Z punktu widzenia EKF zmienia się dostępność detekcji i odstępy między nimi.

1. Dla jednego scenariusza pogrupuj detekcje po `target_id`. Przy łączeniu wyników z wielu scenariuszy użyj klucza `(scenario_id, target_id)`.
2. Przekaż każde `detection.measurement` do historii właściwego obiektu w kolejności rosnących `t`. Pomiń puste skany. Filtr wystartuje przy drugim pomiarze. Po przerwie użyje odstępu od ostatniej detekcji. Między detekcjami aktualny interfejs nie zwraca estymat.
3. Uruchom osobny `track_ekf` dla każdej historii i zachowaj jej ID przy wynikach. Ustaw `EkfConfig.position_std` na wartość `RadarConfig.position_std`. Wartość ta nadal jest stała, więc EKF nie potrzebuje kowariancji dla każdego pomiaru.
4. Zachowaj wybór modelu ruchu dla danego obiektu. `motion_for_kind` wybiera `ballistic` albo `cruise` na podstawie typu dostarczonego przez moduł integrujący. Jeśli w demonstracji wiatr scenariusza ma być znany filtrowi, można przekazać `Scenario.wind` przez `EkfConfig.wind`. Jest to wejście do modelu ruchu, a nie część obserwacji radaru.

Przykład dla przetwarzania całego scenariusza. `kind_by_id` dostarcza wybrany typ każdego obiektu, a `rng` to generator losowania radaru.

```python
from collections import defaultdict

from strawdome.prediction.ekf import EkfConfig, motion_for_kind, track_ekf
from strawdome.radar import scan_scenario

def estimate_tracks(scenario, radar_config, rng, kind_by_id):
    measurements_by_id = defaultdict(list)
    for scan in scan_scenario(scenario, rng, radar_config):
        for detection in scan.detections:
            measurements_by_id[detection.target_id].append(detection.measurement)

    estimates_by_id = {}
    for target_id, measurements in measurements_by_id.items():
        if len(measurements) < 2:
            continue
        config = EkfConfig(
            motion=motion_for_kind(kind_by_id[target_id]),
            position_std=radar_config.position_std,
        )
        estimates_by_id[target_id] = list(track_ekf(measurements, config))
    return estimates_by_id
```
