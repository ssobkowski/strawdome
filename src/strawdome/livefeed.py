from __future__ import annotations

import threading
from dataclasses import dataclass, field

from strawdome.runtime import LiveSession, Observer
from strawdome.world import WorldEvent, WorldSnapshot


@dataclass(frozen=True)
class FeedUpdate:
    snapshot: WorldSnapshot
    events: tuple[WorldEvent, ...] = ()
    finished: bool = False
    error: BaseException | None = None


@dataclass
class LiveFeed:
    session: LiveSession
    speed: float | None = None
    on_tick: Observer | None = None

    _lock: threading.Lock = field(init=False, repr=False)
    _latest: WorldSnapshot = field(init=False, repr=False)
    _events: list[WorldEvent] = field(init=False, repr=False)
    _finished: bool = field(init=False, default=False, repr=False)
    _error: BaseException | None = field(init=False, default=None, repr=False)
    _thread: threading.Thread | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._latest = self.session.snapshot()
        self._events = []
        self._finished = False
        self._error = None
        self._thread = None

    def start(self) -> LiveFeed:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._run,
                name="strawdome-live-feed",
                daemon=True,
            )
            self._thread.start()
        return self

    def _run(self) -> None:
        try:
            for frame in self.session.frames(speed=self.speed, on_tick=self.on_tick):
                with self._lock:
                    self._latest = frame
                    self._events.extend(frame.events)
        except BaseException as exc:  # pragma: no cover
            with self._lock:
                self._error = exc
        finally:
            with self._lock:
                self._finished = True

    def poll(self) -> FeedUpdate:
        with self._lock:
            update = FeedUpdate(
                snapshot=self._latest,
                events=tuple(self._events),
                finished=self._finished,
                error=self._error,
            )
            self._events.clear()
            return update

    def join(self, timeout: float | None = None) -> bool:
        if self._thread is None:
            return False
        self._thread.join(timeout)
        return not self._thread.is_alive()
