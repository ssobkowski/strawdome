import json
import subprocess
import sys
from pathlib import Path


def test_wszystkie_scenariusze_testowe(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    wynik = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.dzialko.testuj_zestaw_danych",
            "--out",
            str(tmp_path),
        ],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )
    assert wynik.returncode == 0, wynik.stderr

    pliki = {sciezka.stem: sciezka for sciezka in tmp_path.glob("*.jsonl")}
    assert set(pliki) == {
        "01_mieszane_priorytety",
        "02_chybienie_i_ponowienie",
        "03_przeciazenie_systemu",
    }

    def kolejnosc(nazwa: str) -> list[int]:
        tekst = pliki[nazwa].read_text(encoding="utf-8")
        rekordy = [json.loads(wiersz) for wiersz in tekst.splitlines()]
        return [r["cel_id"] for r in rekordy if r["type"] == "fire_command"]

    assert kolejnosc("01_mieszane_priorytety") == [101, 102, 104]
    assert kolejnosc("02_chybienie_i_ponowienie").count(201) == 2
    assert 308 not in kolejnosc("03_przeciazenie_systemu")
