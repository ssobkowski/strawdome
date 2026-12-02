# Przykłady modułu działka

Kod biblioteki znajduje się w `src/strawdome/dzialko`. Ten katalog zawiera
wyłącznie demonstracje i nie jest częścią publicznego API pakietu.

## Uruchamianie

Z katalogu głównego projektu:

```powershell
uv run python -m examples.dzialko.demo_dzialko
uv run python -m examples.dzialko.demo_obrotu
uv run python -m examples.dzialko.demo_strzalu
uv run python -m examples.dzialko.demo_scenariusze
uv run python -m examples.dzialko.demo_predykcja
uv run python -m examples.dzialko.demo_planista
uv run python -m examples.dzialko.demo_integracja
```

Program zbierający raport techniczny z wybranej demonstracji:

```powershell
uv run python -m examples.dzialko.run_demos --demo mechanizm
```

Dostępne warianty można sprawdzić przez `--help`. Pliki wynikowe trafiają do
ignorowanego przez Git katalogu `out/`.

`demo_integracja` łączy lokalnie radar, klasyfikator, EKF, predyktor, planistę,
mechanikę działka i zastępczy model kolizji. Jeśli model klasyfikatora jeszcze
nie istnieje, zostanie wytrenowany i zapisany w `models/classifier.joblib`.
Telemetria dla wizualizacji trafia do `out/dzialko/przebieg-integracji.jsonl`.

## Stan implementacji

Model osi używa stałej prędkości obrotu i najkrótszej drogi azymutu, model
pocisku obsługuje grawitację i opcjonalny opór, a celowanie zakłada tor
balistyczny bez oporu. Pełny scenariusz działa lokalnie przez adapter
`SterownikObrony`; docelowy model fizyczny może zastąpić lokalny model kolizji.

`demo_planista` wypisuje komunikaty JSON Lines zgodne z granicą integracyjną
planista → model fizyczny. Rekordy `gun_state` służą do animowania działka,
`planner_decision` do pokazania priorytetów, a `fire_command` zawiera warunki
początkowe pocisku, który powinien utworzyć model fizyczny.

## Gotowy zestaw danych

Trzy scenariusze w `datasets/` można uruchomić jednym poleceniem:

```powershell
uv run python -m examples.dzialko.testuj_zestaw_danych
```

Podsumowania pojawią się w terminalu, a pełny przebieg komunikatów zostanie
zapisany w `out/dzialko/dataset_runs/` jako osobny plik JSONL dla scenariusza.
