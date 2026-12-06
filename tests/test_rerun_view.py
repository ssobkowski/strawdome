import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rerun")

from strawdome.rerun_view import RerunView
from strawdome.runtime import LiveSession
from strawdome.threats import Mortar


def _mortar() -> Mortar:
    return Mortar(
        kind="mortar",
        launch_point=np.zeros(3),
        heading=0.0,
        elevation=math.radians(45.0),
        launch_speed=200.0,
        mass=10.0,
        diameter=0.12,
        cd=0.3,
    )


def test_rerun_view_writes_recording(tmp_path: Path) -> None:
    session = LiveSession.from_threats([_mortar()], dt=0.1, t_max=0.5)
    path = tmp_path / "live.rrd"

    RerunView(session, speed=None, save_path=path).run()

    assert path.stat().st_size > 0
