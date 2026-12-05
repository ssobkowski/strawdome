import math

import numpy as np

from strawdome.livefeed import LiveFeed
from strawdome.runtime import LiveSession
from strawdome.threats import Mortar
from strawdome.world import EventKind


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


def test_live_feed_drains_events_and_finishes() -> None:
    session = LiveSession.from_threats([_mortar()], dt=0.05, t_max=60.0)
    feed = LiveFeed(session, speed=None)

    before = feed.poll()
    assert before.snapshot.t == 0.0
    assert not before.finished
    assert before.events == ()

    feed.start()
    assert feed.join(timeout=10.0)

    update = feed.poll()
    assert update.finished
    assert update.error is None
    assert update.snapshot.t > 0.0
    kinds = {event.kind for event in update.events}
    assert EventKind.THREAT_LAUNCH in kinds
    assert EventKind.THREAT_IMPACT in kinds

    drained = feed.poll()
    assert drained.events == ()
    assert drained.finished
    assert drained.snapshot.t == update.snapshot.t


def test_live_feed_calls_on_tick_before_steps() -> None:
    session = LiveSession.from_threats([_mortar()], dt=0.05, t_max=0.2)
    seen: list[float] = []

    def on_tick(_world, snapshot) -> None:
        seen.append(snapshot.t)

    feed = LiveFeed(session, speed=None, on_tick=on_tick).start()
    assert feed.join(timeout=5.0)

    assert np.allclose(seen, [0.0, 0.05, 0.1, 0.15])
    assert math.isclose(feed.poll().snapshot.t, 0.2)
