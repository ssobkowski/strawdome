import json
from pathlib import Path

from strawdome.scenario import generate_dataset, write_dataset


def test_dataset_roundtrip(tmp_path: Path) -> None:
    scenarios = generate_dataset(3, seed=42)
    write_dataset(scenarios, tmp_path)
    meta = [json.loads(line) for line in (tmp_path / "scenarios.jsonl").read_text().splitlines()]
    assert [m["scenario_id"] for m in meta] == [0, 1, 2]
    for m, sc in zip(meta, scenarios, strict=True):
        assert len(m["threats"]) == len(sc.threats)
        for t in m["threats"]:
            assert t["is_threat"] == (t["hit_zone"] is not None)
    assert (tmp_path / "truth.csv").stat().st_size > 0


def test_generation_is_deterministic() -> None:
    a = generate_dataset(2, seed=5)
    b = generate_dataset(2, seed=5)
    assert [r.trajectory.impact_point.tolist() for sc in a for r in sc.threats] == [
        r.trajectory.impact_point.tolist() for sc in b for r in sc.threats
    ]
