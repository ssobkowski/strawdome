# Zestaw danych testowych planisty

Każdy plik JSON opisuje niezależny przebieg testowy. Można uruchomić cały zestaw:

```powershell
uv run python -m examples.dzialko.testuj_zestaw_danych
```

Komunikaty `gun_state`, `planner_decision`, `fire_command` i `shot_result` zostaną
zapisane jako JSON Lines w `out/dzialko/dataset_runs/`. Ten katalog jest ignorowany
przez Git i może zostać bezpośrednio wykorzystany przez prostą wizualizację.

## Schemat

- `gun` — argumenty konstruktora `Dzialko`.
- `planner` — argumenty `KonfiguracjaPlanisty`.
- `dt`, `duration` — krok i czas trwania testu w sekundach.
- `updates` — prognozy dostarczane planisty w podanym `received_at`.
- `trajectory` — próbki `[t, x, y, z, vx, vy, vz]` w SI.
- `shot_results` — kolejne wyniki strzałów do danego celu; brak wpisu oznacza trafienie.

Identyfikator celu musi pozostać taki sam w modelu fizycznym, radarze, predyktorze
i planowaniu.
