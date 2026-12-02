"""Uruchamianie demonstracji i zapis technicznego raportu wykonania."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

DEMOS = {
    "mechanizm": "examples.dzialko.demo_dzialko",
    "obrot": "examples.dzialko.demo_obrotu",
    "kontrolowana": "examples.dzialko.demo_strzalu",
    "scenariusze": "examples.dzialko.demo_scenariusze",
    "predykcja": "examples.dzialko.demo_predykcja",
    "planista": "examples.dzialko.demo_planista",
    "zestaw_danych": "examples.dzialko.testuj_zestaw_danych",
}


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", choices=DEMOS, default="mechanizm")
    parser.add_argument("--out", type=Path, default=root / "out" / "demonstracje")
    parser.add_argument("--timeout", type=int, help="Opcjonalny limit czasu w sekundach")
    args = parser.parse_args()
    if args.timeout is not None and args.timeout <= 0:
        parser.error("--timeout musi być dodatni")
    if not (root / "src" / "strawdome").is_dir():
        parser.error("Nie znaleziono pakietu src/strawdome.")

    started = datetime.now(UTC)
    folder = args.out.resolve() / (started.strftime("%Y%m%dT%H%M%S_%fZ") + "_" + args.demo)
    folder.mkdir(parents=True, exist_ok=False)
    stdout_path = folder / "stdout.txt"
    stderr_path = folder / "stderr.txt"
    module = DEMOS[args.demo]
    environment = os.environ.copy()
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONUNBUFFERED"] = "1"

    print(f"Demonstracja: {args.demo}", flush=True)
    print(f"Katalog wyników: {folder}", flush=True)
    before = perf_counter()
    with (
        stdout_path.open("w", encoding="utf-8") as stdout,
        stderr_path.open("w", encoding="utf-8") as stderr,
    ):
        try:
            result = subprocess.run(
                [sys.executable, "-B", "-m", module],
                cwd=root,
                env=environment,
                stdout=stdout,
                stderr=stderr,
                timeout=args.timeout,
                check=False,
            )
            status = "zakonczono" if result.returncode == 0 else "blad"
            code = result.returncode
        except subprocess.TimeoutExpired:
            status, code = "limit_czasu", 124
            stderr.write("Przekroczono zadany limit czasu.\n")
        except KeyboardInterrupt:
            status, code = "przerwano", 130
            stderr.write("Przerwano uruchomienie z klawiatury.\n")
        except OSError as error:
            status, code = "blad_uruchomienia", 127
            stderr.write(f"{error}\n")

    duration = perf_counter() - before
    report_path = folder / "raport.csv"
    with report_path.open("w", newline="", encoding="utf-8-sig") as report:
        writer = csv.writer(report, delimiter=";")
        writer.writerow(
            [
                "start_utc",
                "demo",
                "modul",
                "python",
                "katalog_projektu",
                "status",
                "kod_wyjscia",
                "czas_wykonania_s",
                "limit_czasu_s",
            ]
        )
        writer.writerow(
            [
                started.isoformat(),
                args.demo,
                module,
                sys.executable,
                str(root),
                status,
                code,
                f"{duration:.3f}",
                args.timeout,
            ]
        )

    print(stdout_path.read_text(encoding="utf-8", errors="replace"), end="")
    print(stderr_path.read_text(encoding="utf-8", errors="replace"), end="", file=sys.stderr)
    print(f"Status wykonania: {status}; kod procesu: {code}; czas: {duration:.2f} s")
    print("Status opisuje wykonanie programu. Wyniki demonstracji są w stdout.txt.")
    print(f"Raport: {report_path}")
    return code if 0 <= code <= 255 else 1


if __name__ == "__main__":
    raise SystemExit(main())
