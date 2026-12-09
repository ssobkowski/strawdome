from __future__ import annotations

import math
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from strawdome.physics import Vec
from strawdome.radar import RadarScan
from strawdome.runtime import LiveSession, Observer
from strawdome.scenario import ProtectedZone
from strawdome.world import Body, EventKind, WorldEvent, WorldSnapshot

if TYPE_CHECKING:
    from strawdome.pipeline import Track

KM = 1e-3

THREAT_COLORS: dict[str, tuple[int, int, int, int]] = {
    "mortar": (246, 189, 96, 255),
    "rocket_short": (242, 132, 130, 255),
    "rocket_long": (230, 57, 70, 255),
    "drone": (132, 165, 157, 255),
    "cruise_missile": (178, 141, 255, 255),
}
FALLBACK_THREAT_COLOR = (255, 120, 120, 255)
INTERCEPTOR_COLOR = (53, 211, 232, 255)
HIT_COLOR = (255, 176, 32, 255)
MISS_COLOR = (141, 153, 168, 255)
IMPACT_COLOR = (255, 91, 91, 255)
EXPIRED_COLOR = (170, 170, 170, 255)
ZONE_COLOR = (98, 195, 112, 255)
BUILDING_COLOR = (90, 94, 104, 255)
BUILDING_COLOR_SPREAD = 22
TRAIL_WIDTH_PX = 1.5
THREAT_HEAD_PX = 5.0
INTERCEPTOR_HEAD_PX = 4.0
EVENT_MARKER_PX = 8.0
WIND_COLOR = (150, 158, 172, 255)
WIND_RING_COLOR = (120, 126, 138, 255)
FADE_SECONDS = 5.0
DETECTION_COLOR = (20, 110, 200, 220)
DETECTION_PX = 2.5
PREDICTION_ALPHA = 80
PREDICTION_WIDTH_PX = 1.0
PREDICTED_IMPACT_COLOR = (236, 64, 196, 255)
PREDICTED_IMPACT_RADIUS_KM = 0.05
PREDICTED_IMPACT_WIDTH_PX = 2.0
RESIDUAL_COLOR = (20, 110, 200, 120)
RESIDUAL_WIDTH_PX = 1.0
ERROR_RADAR_COLOR = (235, 140, 52, 255)
ERROR_EKF_COLOR = (120, 220, 140, 255)
ERROR_LINE_WIDTH = 2.0


def _as_km(point: Vec | np.ndarray) -> np.ndarray:
    return np.asarray(point, dtype=float) * KM


def _speed(state: Vec) -> float:
    return float(np.linalg.norm(state[3:6]))


def _dashed(path: np.ndarray, dash_km: float = 0.25, gap_km: float = 0.15) -> list[np.ndarray]:
    """Split a polyline into runs of equal arc length: Rerun line strips have no dash style.

    Chunking by point count instead would give dashes of uneven length wherever the
    samples are spaced unevenly along the path (e.g. a faster/slower stretch of flight).
    """
    if len(path) < 2:
        return [path] if len(path) else []
    step = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(step)])
    total = cum[-1]
    if total <= 0.0:
        return [path]

    def point_at(s: float) -> np.ndarray:
        s = min(max(s, 0.0), total)
        return np.array([np.interp(s, cum, path[:, axis]) for axis in range(path.shape[1])])

    segments: list[np.ndarray] = []
    s = 0.0
    while s < total:
        end = min(s + dash_km, total)
        inner = path[(cum > s) & (cum < end)]
        segments.append(np.vstack([point_at(s), inner, point_at(end)]))
        s = end + gap_km
    return segments


def _wind_arrow_strips(
    center: tuple[float, float], direction: np.ndarray, radius: float
) -> list[np.ndarray]:
    origin = np.array(center, dtype=float)
    d = np.asarray(direction, dtype=float)
    perp = np.array([-d[1], d[0]])
    tip = origin + d * 0.85 * radius
    tail = origin - d * 0.85 * radius
    barb = tip - d * 0.3 * radius
    return [
        np.array([tail, tip]),
        np.array([barb + perp * 0.18 * radius, tip]),
        np.array([barb - perp * 0.18 * radius, tip]),
    ]


def _reticle_strips(center: np.ndarray, radius: float, samples: int = 33) -> list[np.ndarray]:
    """Ring + crosshair at a point, so a predicted impact doesn't read as a live body."""
    theta = np.linspace(0.0, 2.0 * math.pi, samples)
    ring = center + radius * np.column_stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)])
    cross_x = center + radius * np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    cross_y = center + radius * np.array([[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
    return [ring, cross_x, cross_y]


def _zone_seed(name: str) -> int:
    return int(zlib.crc32(name.encode("utf-8")))


def _building_layout(zone: ProtectedZone) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(_zone_seed(zone.name))
    radius_m = float(zone.radius)
    cell = max(radius_m * 0.15, 1.0)
    span = math.ceil(2.0 * radius_m / cell)

    centers_km: list[np.ndarray] = []
    half_sizes_km: list[np.ndarray] = []
    colors: list[np.ndarray] = []

    base = np.asarray(BUILDING_COLOR[:3], dtype=float)
    limit = 0.82 * radius_m
    for ix in range(span):
        for iy in range(span):
            x = -radius_m + (ix + 0.5) * cell + float(rng.uniform(-0.28, 0.28)) * cell
            y = -radius_m + (iy + 0.5) * cell + float(rng.uniform(-0.28, 0.28)) * cell
            if math.hypot(x, y) > limit or rng.random() < 0.22:
                continue

            width = cell * float(rng.uniform(0.35, 0.78))
            depth = cell * float(rng.uniform(0.35, 0.78))
            # Taller blocks toward the middle, like a downtown core.
            core = 1.0 - min(math.hypot(x, y) / max(limit, 1.0), 1.0)
            height = depth * float(rng.uniform(0.25, 0.9)) * (0.6 + 1.8 * core)
            height = float(np.clip(height, 8.0, 0.10 * radius_m))

            centers_km.append(np.array([zone.center[0] + x, zone.center[1] + y, 0.5 * height]) * KM)
            half_sizes_km.append(np.array([0.5 * width, 0.5 * depth, 0.5 * height]) * KM)
            shade = base + rng.uniform(-0.5, 1.0) * BUILDING_COLOR_SPREAD
            colors.append(np.append(np.clip(shade, 0.0, 255.0), 50.0))

    if not centers_km:
        empty = np.zeros((0, 3))
        return empty, empty, np.zeros((0, 4), dtype=np.uint8)
    # Rerun reads a float color array as normalized 0..1, not 0..255: cast to uint8
    # or the alpha channel (255.0) wraps to ~1/255, making every building near-invisible.
    return (
        np.asarray(centers_km),
        np.asarray(half_sizes_km),
        np.asarray(colors, dtype=np.uint8),
    )


def _circle(radius: float, center: tuple[float, float], samples: int = 121) -> np.ndarray:
    # Start at the south point so the strip label sits *below* the zone.
    theta = np.linspace(math.pi, 3.0 * math.pi, samples)
    return (
        np.column_stack(
            (
                center[0] + radius * np.sin(theta),
                center[1] + radius * np.cos(theta),
                np.full_like(theta, 0.01 / KM),
            )
        )
        * KM
    )


class RerunView:
    def __init__(
        self,
        session: LiveSession,
        *,
        zones: Sequence[ProtectedZone] = (),
        speed: float | None = 1.0,
        on_tick: Observer | None = None,
        app_id: str = "strawdome",
        spawn: bool = True,
        save_path: Path | None = None,
    ) -> None:
        try:
            import rerun as rr
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError(
                "the Rerun view needs the optional 'rerun' extra: "
                "uv sync --extra rerun && uv run --extra rerun "
                "strawdome live --view rerun"
            ) from exc

        self.session = session
        self.speed = speed
        self.on_tick = on_tick
        self._zones = tuple(zones)
        self._rr: Any = rr
        self._trails: dict[tuple[str, int], list[Vec]] = {}
        self._last_position: dict[tuple[str, int], Vec] = {}
        self._last_time: dict[tuple[str, int], float] = {}
        self._trail_colors: dict[tuple[str, int], tuple[int, int, int, int]] = {}
        # Entity path -> (frozen geometry, color, fade-out deadline).
        self._trail_fades: dict[str, tuple[np.ndarray, tuple[int, int, int, int], float]] = {}
        self._marker_fades: dict[
            str, tuple[list[float], tuple[int, int, int, int], str, float]
        ] = {}
        self._active: dict[str, set[int]] = {"threats": set(), "interceptors": set()}
        self._seen_events: set[tuple[object, ...]] = set()
        self._last_event = "waiting for the first frame"
        self._score = {"shots": 0, "hits": 0, "zone_impacts": 0}
        # (scan time, detected position [m]) for each ring still expanding.
        # target id -> (time, true position [m]) at its latest radar detection.
        self._truth_at_detection: dict[int, tuple[float, np.ndarray]] = {}
        # target id -> latest predicted impact point [m], for the miss-distance plot.
        self._predicted_impacts: dict[int, np.ndarray] = {}

        blueprint = self._make_blueprint(zones)
        rr.init(app_id, spawn=spawn and save_path is None, default_blueprint=blueprint)
        if save_path is not None:
            rr.save(save_path)
        rr.send_blueprint(blueprint)
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        self._log_setup(zones)
        for source, color in (("radar", ERROR_RADAR_COLOR), ("EKF", ERROR_EKF_COLOR)):
            rr.log(
                f"predictions/error_m/{source}",
                rr.SeriesLines(colors=[color], names=[source], widths=[ERROR_LINE_WIDTH]),
                static=True,
            )

    # ---------------------------------------------------------------- blueprint
    def _make_blueprint(self, zones: Sequence[ProtectedZone]) -> Any:
        import rerun.blueprint as rrb

        focus, target = self._camera_pose(zones)
        return rrb.Blueprint(
            rrb.Vertical(
                rrb.Spatial3DView(
                    origin="world",
                    name="Straw Dome live",
                    eye_controls=rrb.EyeControls3D(position=focus, look_target=target),
                    line_grid=rrb.LineGrid3D(spacing=1.0),
                ),
                rrb.Horizontal(
                    rrb.TextLogView(origin="events", name="events"),
                    rrb.Tabs(
                        rrb.TimeSeriesView(origin="predictions/error_m", name="radar vs EKF [m]"),
                        rrb.TimeSeriesView(
                            origin="predictions/time_to_impact_s", name="time to impact [s]"
                        ),
                        rrb.TimeSeriesView(origin="metrics", name="counts"),
                        active_tab=0,
                    ),
                    column_shares=[1.0, 1.0],
                ),
                row_shares=[4.0, 1.0],
            ),
            rrb.BlueprintPanel(state=rrb.PanelState.Collapsed),
            rrb.SelectionPanel(state=rrb.PanelState.Expanded),
        )

    @staticmethod
    def _primary_zone(zones: Sequence[ProtectedZone]) -> ProtectedZone | None:
        zone = next((zone for zone in zones if zone.name == "city"), None)
        return zone or (zones[0] if zones else None)

    @classmethod
    def _camera_pose(cls, zones: Sequence[ProtectedZone]) -> tuple[list[float], list[float]]:
        zone = cls._primary_zone(zones)
        if zone is None:
            return [0.0, -6.0, 3.5], [0.0, 0.0, 0.5]

        target = np.array([zone.center[0] * KM, zone.center[1] * KM, 0.5])
        distance = 3.5 * max(zone.radius * KM, 1.0)
        offset = np.array([0.0, -0.85, 0.55]) * distance
        return (target + offset).tolist(), target.tolist()

    # ------------------------------------------------------------------ static
    def _log_setup(self, zones: Sequence[ProtectedZone]) -> None:
        rr = self._rr
        for zone in zones:
            rr.log(
                f"world/zones/{zone.name}",
                rr.LineStrips3D(
                    [_circle(zone.radius, zone.center)],
                    colors=[ZONE_COLOR],
                    radii=[rr.Radius.ui_points(1.5)],
                    labels=[zone.name],
                    show_labels=True,
                ),
                static=True,
            )
            self._log_buildings(zone)

        self._log_wind_compass()

    def _log_wind_compass(self) -> None:
        rr = self._rr
        wind = np.asarray(self.session.world.wind, dtype=float)
        speed = float(math.hypot(wind[0], wind[1]))

        zone = self._primary_zone(self._zones)
        zone_center = np.array(zone.center if zone else (0.0, 0.0), dtype=float)
        zone_radius = float(zone.radius) if zone else 1000.0
        radius = 0.22 * zone_radius
        offset = (zone_radius + 1.5 * radius) / math.sqrt(2.0)
        center = zone_center - offset

        def on_ground(points: np.ndarray) -> np.ndarray:
            xy = np.asarray(points, dtype=float)
            return np.column_stack([xy, np.full(len(xy), 10.0)]) * KM

        theta = np.linspace(0.0, 2.0 * math.pi, 121)
        ring = center + radius * np.column_stack([np.sin(theta), np.cos(theta)])
        north_tick = center + radius * np.array([[0.0, 1.0], [0.0, 1.2]])
        rr.log(
            "world/wind/ring",
            rr.LineStrips3D(
                [on_ground(ring), on_ground(north_tick)],
                colors=[WIND_RING_COLOR],
                radii=[rr.Radius.ui_points(1.0)],
            ),
            static=True,
        )
        if speed > 1e-9:
            strips = _wind_arrow_strips((center[0], center[1]), wind[:2] / speed, radius)
            rr.log(
                "world/wind/arrow",
                rr.LineStrips3D(
                    [on_ground(strip) for strip in strips],
                    colors=[WIND_COLOR],
                    radii=[rr.Radius.ui_points(2.5)],
                ),
                static=True,
            )
        for name, offset_y, text in (
            ("north", 1.35, "N"),
            ("speed", -1.35, f"wind {speed:.1f} m/s"),
        ):
            rr.log(
                f"world/wind/{name}",
                rr.Points3D(
                    on_ground([center + radius * np.array([0.0, offset_y])]),
                    colors=[WIND_COLOR],
                    radii=[rr.Radius.ui_points(0.1)],
                    labels=[text],
                    show_labels=True,
                ),
                static=True,
            )

    def _log_buildings(self, zone: ProtectedZone) -> None:
        centers, half_sizes, colors = _building_layout(zone)
        if len(centers) == 0:
            return
        rr = self._rr
        rr.log(
            f"world/zones/{zone.name}/buildings",
            rr.Boxes3D(
                centers=centers,
                half_sizes=half_sizes,
                colors=colors,
                fill_mode=rr.components.FillMode.Solid,
            ),
            static=True,
        )

    # ------------------------------------------------------------------- frames
    def log_scan(self, scan: RadarScan) -> None:
        rr = self._rr
        rr.set_time("sim_time", duration=scan.t)
        rr.log(
            "world/radar/detections",
            rr.Points3D(
                [_as_km(d.measurement.position) for d in scan.detections],
                colors=[DETECTION_COLOR] * len(scan.detections),
                radii=[rr.Radius.ui_points(DETECTION_PX)] * len(scan.detections),
            ),
        )

        # The scan is taken before the world steps, so the bodies still sit at scan.t.
        residuals: list[np.ndarray] = []
        errors: list[float] = []
        for detection in scan.detections:
            body = self.session.world.threats.get(detection.target_id)
            if body is None or body.state is None:
                continue
            truth = np.asarray(body.state[:3], dtype=float)
            measured = np.asarray(detection.measurement.position, dtype=float)
            residuals.append(np.array([truth, measured]) * KM)
            errors.append(float(np.linalg.norm(measured - truth)))
            self._truth_at_detection[detection.target_id] = (scan.t, truth)
        if errors:
            rr.log("predictions/error_m/radar", rr.Scalars([float(np.mean(errors))]))
        rr.log(
            "world/radar/residuals",
            rr.LineStrips3D(
                residuals,
                colors=[RESIDUAL_COLOR] * len(residuals),
                radii=[rr.Radius.ui_points(RESIDUAL_WIDTH_PX)] * len(residuals),
            ),
        )

    def log_predictions(self, t: float, tracks: dict[int, Track]) -> None:
        """Predicted path and impact point per track, plus the prediction plots."""
        rr = self._rr
        rr.set_time("sim_time", duration=t)
        ekf_errors: list[float] = []
        for target_id, track in tracks.items():
            if not track.predictions or not track.estimates:
                continue
            prediction = track.predictions[-1]
            estimate = track.estimates[-1]
            base = THREAT_COLORS.get(track.kind, FALLBACK_THREAT_COLOR)
            color = (base[0], base[1], base[2], PREDICTION_ALPHA)
            future = prediction.path.t >= t
            path = prediction.path.pos[future] if future.sum() >= 2 else prediction.path.pos
            zone = prediction.zone or "no zone"
            time_left = prediction.impact_time - t

            dashed = _dashed(np.asarray(path, dtype=float) * KM)
            rr.log(
                f"world/predictions/{target_id}/path",
                rr.LineStrips3D(
                    dashed,
                    colors=[color] * len(dashed),
                    radii=[rr.Radius.ui_points(PREDICTION_WIDTH_PX)] * len(dashed),
                ),
            )
            reticle = _reticle_strips(_as_km(prediction.impact_point), PREDICTED_IMPACT_RADIUS_KM)
            rr.log(
                f"world/predictions/{target_id}/impact",
                rr.LineStrips3D(
                    reticle,
                    colors=[PREDICTED_IMPACT_COLOR],
                    radii=[rr.Radius.ui_points(PREDICTED_IMPACT_WIDTH_PX)],
                    labels=[f"#{target_id} {track.kind} -> {zone}  {time_left:.1f}s"],
                    show_labels=True,
                ),
            )
            self._predicted_impacts[target_id] = np.asarray(prediction.impact_point, dtype=float)

            rr.log(f"predictions/time_to_impact_s/{target_id}", rr.Scalars([time_left]))
            # Compare against the truth at the estimate's own time: when the radar
            # missed this target on the latest scan, the estimate is a scan old.
            truth = self._truth_at_detection.get(target_id)
            if truth is not None and abs(truth[0] - estimate.t) < 1e-6:
                ekf_errors.append(float(np.linalg.norm(estimate.state[:3] - truth[1])))
        if ekf_errors:
            rr.log("predictions/error_m/EKF", rr.Scalars([float(np.mean(ekf_errors))]))

    def _clear_predictions(self, active: dict[int, Vec]) -> None:
        rr = self._rr
        for target_id in [tid for tid in self._predicted_impacts if tid not in active]:
            rr.log(f"world/predictions/{target_id}", rr.Clear(recursive=True))
            del self._predicted_impacts[target_id]

    def log_frame(self, frame: WorldSnapshot) -> None:
        rr = self._rr
        rr.set_time("sim_time", duration=frame.t)
        self._expire_fades(frame.t)

        for target_id, state in frame.threat_states.items():
            body = self.session.world.threats.get(target_id)
            kind = body.model.kind if body is not None else "threat"
            self._log_body(
                "threats",
                target_id,
                state[:3],
                THREAT_COLORS.get(kind, FALLBACK_THREAT_COLOR),
                radius_px=THREAT_HEAD_PX,
                label=f"#{target_id} {kind}",
                t=frame.t,
            )
            self._log_threat_info(target_id, state, kind, body, frame.t)

        for shot_id, state in frame.interceptor_states.items():
            self._log_body(
                "interceptors",
                shot_id,
                state[:3],
                INTERCEPTOR_COLOR,
                radius_px=INTERCEPTOR_HEAD_PX,
                label=f"shot {shot_id}",
                t=frame.t,
            )
            self._log_interceptor_info(shot_id, state, frame.t)

        self._clear_inactive("threats", frame.threat_states, frame.t)
        self._clear_inactive("interceptors", frame.interceptor_states, frame.t)

        for event in frame.events:
            self._log_impact_miss(event)
        self._clear_predictions(frame.threat_states)

        for event in frame.events:
            self._log_event(event)

        rr.set_time("sim_time", duration=frame.t)
        rr.log("metrics/active_threats", rr.Scalars([len(frame.threat_states)]))
        rr.log("metrics/active_interceptors", rr.Scalars([len(frame.interceptor_states)]))
        for name, count in self._score.items():
            rr.log(f"metrics/{name}", rr.Scalars([count]))

    def _log_threat_info(
        self,
        target_id: int,
        state: Vec,
        kind: str,
        body: Body | None,
        t: float,
    ) -> None:
        speed = _speed(state)
        altitude = float(state[2]) * KM
        climb = float(state[5])
        zone = self._zone_info(state[:3])
        values: dict[str, Any] = {
            "summary": (
                f"#{target_id} {kind}  v={speed:.0f} m/s  "
                f"alt={altitude:.2f} km  climb={climb:+.0f} m/s  {zone}"
            ),
            "role": "threat",
            "kind": kind,
            "speed_m_s": round(speed, 1),
            "altitude_km": round(altitude, 3),
            "climb_m_s": round(climb, 1),
            "range_km": round(math.hypot(float(state[0]), float(state[1])) * KM, 2),
            "nearest_zone": zone,
        }
        if body is not None:
            values["flight_s"] = round(t - body.model.launch_time, 2)
        self._rr.log(f"world/threats/{target_id}/head", self._rr.AnyValues(**values))

    def _log_interceptor_info(self, shot_id: int, state: Vec, t: float) -> None:
        body = self.session.world.interceptors.get(shot_id)
        target_id = body.target_id if body is not None else None
        speed = _speed(state)
        altitude = float(state[2]) * KM
        climb = float(state[5])
        target_text = f"#{target_id}" if target_id is not None else "unknown"
        range_to_target: float | None = None
        if target_id is not None and target_id in self.session.world.threats:
            target = self.session.world.threats[target_id].state
            if target is not None:
                range_to_target = float(np.linalg.norm(state[:3] - target[:3])) * KM
        summary = f"shot {shot_id} -> {target_text}  v={speed:.0f} m/s  alt={altitude:.2f} km"
        if range_to_target is not None:
            summary += f"  target={range_to_target:.2f} km"
        values: dict[str, Any] = {
            "summary": summary,
            "role": "interceptor",
            "target": target_text,
            "speed_m_s": round(speed, 1),
            "altitude_km": round(altitude, 3),
            "climb_m_s": round(climb, 1),
            "range_km": round(math.hypot(float(state[0]), float(state[1])) * KM, 2),
        }
        if range_to_target is not None:
            values["range_to_target_km"] = round(range_to_target, 2)
        if body is not None:
            values["flight_s"] = round(t - body.model.launch_time, 2)
        self._rr.log(f"world/interceptors/{shot_id}/head", self._rr.AnyValues(**values))

    def _clear_inactive(self, group: str, states: dict[int, Vec], t: float) -> None:
        rr = self._rr
        active = set(states)
        for body_id in self._active[group] - active:
            rr.log(f"world/{group}/{body_id}/head", rr.Points3D([]))

            key = (group, body_id)
            last_t = self._last_time.pop(key, t)
            trail = self._trails.pop(key, None)
            color = self._trail_colors.pop(key, MISS_COLOR)
            self._last_position.pop(key, None)
            if trail:
                # The frozen trail is re-logged with a shrinking alpha until the
                # deadline, then cleared. Nothing is ever logged ahead of the
                # simulation clock, so the live viewer never jumps forward.
                self._trail_fades[f"world/{group}/{body_id}/trail"] = (
                    np.asarray(trail) * KM,
                    color,
                    last_t + FADE_SECONDS,
                )
        self._active[group] = active

    @staticmethod
    def _fade_alpha(t: float, deadline: float) -> float:
        return float(np.clip((deadline - t) / FADE_SECONDS, 0.0, 1.0))

    def _expire_fades(self, t: float) -> None:
        rr = self._rr
        for path, (points, color, deadline) in list(self._trail_fades.items()):
            alpha = self._fade_alpha(t, deadline)
            if alpha <= 0.0:
                rr.log(path, rr.LineStrips3D([]))
                del self._trail_fades[path]
                continue
            rr.log(
                path,
                rr.LineStrips3D(
                    [points],
                    colors=[(color[0], color[1], color[2], round(255 * alpha))],
                    radii=[rr.Radius.ui_points(TRAIL_WIDTH_PX)],
                ),
            )
        for path, (position, color, label, deadline) in list(self._marker_fades.items()):
            alpha = self._fade_alpha(t, deadline)
            if alpha <= 0.0:
                rr.log(path, rr.Points3D([]))
                del self._marker_fades[path]
                continue
            rr.log(
                path,
                rr.Points3D(
                    [position],
                    colors=[(color[0], color[1], color[2], round(255 * alpha))],
                    radii=[rr.Radius.ui_points(EVENT_MARKER_PX)],
                    labels=[label],
                    show_labels=True,
                ),
            )

    def _zone_info(self, position: Vec) -> str:
        nearest: tuple[float, str] | None = None
        for zone in self._zones:
            distance = (
                math.hypot(position[0] - zone.center[0], position[1] - zone.center[1]) - zone.radius
            )
            if nearest is None or distance < nearest[0]:
                nearest = (distance, zone.name)
        if nearest is None:
            return "none"
        distance, name = nearest
        return f"inside {name}" if distance <= 0.0 else f"{name} +{distance * KM:.1f} km"

    def _log_body(
        self,
        group: str,
        body_id: int,
        position: Vec,
        color: tuple[int, int, int, int],
        *,
        radius_px: float,
        label: str,
        t: float,
    ) -> None:
        rr = self._rr
        key = (group, body_id)
        point = np.asarray(position, dtype=float)
        previous = self._last_position.get(key)
        if previous is None or not np.array_equal(previous, point):
            trail = self._trails.setdefault(key, [])
            trail.append(point.copy())
            self._last_position[key] = point.copy()
            self._last_time[key] = t
            self._trail_colors[key] = color
            rr.log(
                f"world/{group}/{body_id}/trail",
                rr.LineStrips3D(
                    [np.asarray(trail) * KM],
                    colors=[color],
                    radii=[rr.Radius.ui_points(TRAIL_WIDTH_PX)],
                ),
            )

        rr.log(
            f"world/{group}/{body_id}/head",
            rr.Points3D(
                [_as_km(point)],
                colors=[color],
                radii=[rr.Radius.ui_points(radius_px)],
                labels=[label],
                show_labels=False,
            ),
        )

    def _log_event(self, event: WorldEvent) -> None:
        key = (
            event.kind,
            event.body_id,
            event.target_id,
            round(event.time, 9),
        )
        if key in self._seen_events:
            return
        self._seen_events.add(key)
        self._count(event)

        text = self._event_text(event)
        self._last_event = f"t={event.time:6.2f}s  {text}"
        self._rr.set_time("sim_time", duration=event.time)
        self._rr.log("events/log", self._rr.TextLog(self._last_event))

        if event.point is None:
            return
        if event.kind == EventKind.HIT:
            color, name = HIT_COLOR, "HIT"
        elif event.kind == EventKind.MISS:
            color, name = MISS_COLOR, "MISS"
        elif event.kind == EventKind.THREAT_IMPACT:
            color, name = IMPACT_COLOR, "IMPACT"
        elif event.kind == EventKind.THREAT_EXPIRED:
            color, name = EXPIRED_COLOR, "EXPIRED"
        else:
            return

        rr = self._rr
        path = f"world/events/{event.kind.value}/{event.body_id}"
        rr.log(
            path,
            rr.Points3D(
                [_as_km(event.point)],
                colors=[color],
                radii=[rr.Radius.ui_points(EVENT_MARKER_PX)],
                labels=[name],
                show_labels=True,
            ),
        )
        # Faded out later by ``_expire_fades``, once the deadline approaches.
        self._marker_fades[path] = (
            _as_km(event.point).tolist(),
            color,
            name,
            event.time + FADE_SECONDS,
        )

    def _log_impact_miss(self, event: WorldEvent) -> None:
        """How far the last prediction was from where the threat really came down."""
        if event.kind != EventKind.THREAT_IMPACT or event.point is None:
            return
        predicted = self._predicted_impacts.get(event.body_id)
        if predicted is None:
            return
        miss = float(math.hypot(*(np.asarray(event.point)[:2] - predicted[:2])))
        self._rr.set_time("sim_time", duration=event.time)
        self._rr.log(
            "events/log",
            self._rr.TextLog(
                f"t={event.time:6.2f}s  predicted impact #{event.body_id} off by {miss:.0f} m"
            ),
        )

    def _count(self, event: WorldEvent) -> None:
        """Running score for the counts plot."""
        if event.kind == EventKind.INTERCEPTOR_LAUNCH:
            self._score["shots"] += 1
        elif event.kind == EventKind.HIT:
            self._score["hits"] += 1
        elif (
            event.kind == EventKind.THREAT_IMPACT
            and event.point is not None
            and any(zone.contains(event.point) for zone in self._zones)
        ):
            self._score["zone_impacts"] += 1

    @staticmethod
    def _event_text(event: WorldEvent) -> str:
        if event.kind == EventKind.HIT:
            return f"HIT  shot {event.body_id} -> threat #{event.target_id}"
        if event.kind == EventKind.MISS:
            return f"miss  shot {event.body_id} -> threat #{event.target_id}"
        if event.kind == EventKind.THREAT_LAUNCH:
            return f"launch  threat #{event.body_id}"
        if event.kind == EventKind.INTERCEPTOR_LAUNCH:
            return f"launch  interceptor {event.body_id} -> #{event.target_id}"
        if event.kind == EventKind.THREAT_IMPACT:
            return f"impact  threat #{event.body_id}"
        return f"expired  threat #{event.body_id}"

    # ---------------------------------------------------------------------- run
    def run(self) -> WorldSnapshot:
        final = self.session.snapshot()
        try:
            for final in self.session.frames(speed=self.speed, on_tick=self.on_tick):
                self.log_frame(final)
        finally:
            self.close()
        return final

    def close(self) -> None:
        self._rr.disconnect()
