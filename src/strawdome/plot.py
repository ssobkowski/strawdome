"""3D visualisation of a scenario (matplotlib)."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import proj3d

from strawdome.physics import GRAVITY, SPEED_OF_SOUND, Vec, air_density, drag_acceleration
from strawdome.pipeline import SimulationResult
from strawdome.scenario import Scenario
from strawdome.threats import Ballistic, Rocket


def _show(fig: plt.Figure, save: Path | None) -> None:
    if save:
        fig.savefig(save, dpi=120, bbox_inches="tight")
    else:
        plt.show()


def _wind_label(wind: Vec) -> str:
    return (
        f"w = ({wind[0]:.1f}, {wind[1]:.1f}, {wind[2]:.1f}) m/s, "
        f"|w| = {math.hypot(wind[0], wind[1]):.1f} m/s"
    )


def _rotating_compass(
    fig: plt.Figure, ax3d: plt.Axes, wind: Vec, rect: tuple[float, float, float, float]
) -> None:
    cax = fig.add_axes(rect)
    cax.set_xlim(-1.5, 1.5)
    cax.set_ylim(-1.5, 1.5)
    cax.set_aspect("equal")
    cax.axis("off")
    (ring,) = cax.plot([], [], color="0.6", lw=1)
    n_lbl = cax.text(0, 0, "N", ha="center", va="center", fontsize="small")
    e_lbl = cax.text(0, 0, "E", ha="center", va="center", fontsize="small")
    speed = math.hypot(wind[0], wind[1])
    arrow = (
        cax.annotate(
            "", xy=(0, 0), xytext=(0, 0), arrowprops={"arrowstyle": "-|>", "lw": 2, "color": "k"}
        )
        if speed > 1e-9
        else None
    )
    theta = np.linspace(0, 2 * math.pi, 73)
    ring.set_data(np.cos(theta), np.sin(theta))
    cax.set_title("wind", fontsize="small")
    w_dir = np.array([wind[0], wind[1]]) / max(speed, 1e-9)

    def update(_event: object = None) -> None:
        (x0, x1), (y0, y1), (z0, _) = ax3d.get_xlim(), ax3d.get_ylim(), ax3d.get_zlim()
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        xs, ys, _ = proj3d.proj_transform(
            np.array([cx, cx]),
            np.array([cy, cy + 0.1 * (y1 - y0)]),
            np.array([z0, z0]),
            ax3d.get_proj(),
        )
        pix = ax3d.transData.transform(np.column_stack([xs, ys]))
        north = pix[1] - pix[0]
        phi = math.atan2(north[1], north[0]) - math.pi / 2
        c, s_ = math.cos(phi), math.sin(phi)
        rot = np.array([[c, -s_], [s_, c]])
        n_lbl.set_position(1.3 * rot @ [0.0, 1.0])
        e_lbl.set_position(1.3 * rot @ [1.0, 0.0])
        if arrow is not None:
            w = rot @ w_dir
            arrow.xy = tuple(w)
            arrow.set_position(tuple(-w))

    fig.canvas.draw()
    update()
    fig.canvas.mpl_connect("motion_notify_event", lambda e: (update(), fig.canvas.draw_idle()))
    fig.canvas.mpl_connect("resize_event", update)


def _wind_compass(parent: plt.Axes, wind: Vec) -> None:
    ax = parent.inset_axes((0.02, 0.72, 0.22, 0.22))
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="0.7"))
    ax.text(0, 1.1, "N", ha="center", va="bottom", fontsize="small")
    ax.text(1.1, 0, "E", ha="left", va="center", fontsize="small")
    speed = math.hypot(wind[0], wind[1])
    if speed > 1e-9:
        ax.annotate(
            "",
            xy=(wind[0] / speed, wind[1] / speed),
            xytext=(-wind[0] / speed, -wind[1] / speed),
            arrowprops={"arrowstyle": "-|>", "lw": 2, "color": "k"},
        )
    ax.set_title(f"wind {speed:.1f} m/s", fontsize="small")


def plot_scenario(sc: Scenario, save: Path | None = None) -> None:
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(projection="3d")
    km = 1e-3

    theta = np.linspace(0, 2 * math.pi, 100)
    for z in sc.config.zones:
        ax.plot(
            (z.center[0] + z.radius * np.sin(theta)) * km,
            (z.center[1] + z.radius * np.cos(theta)) * km,
            0,
            color="tab:green",
        )
        ax.text(z.center[0] * km, z.center[1] * km, 0, z.name, color="tab:green")

    for r in sc.threats:
        pos = r.trajectory.pos * km
        color = "tab:red" if r.is_threat else "tab:blue"
        ax.plot(*pos.T, color=color, label=f"#{r.target_id} {r.threat.kind}")
        ax.scatter(*pos[-1], marker="x", s=60, color=color)

    _rotating_compass(fig, ax, sc.wind, (0.78, 0.04, 0.18, 0.18))

    ax.set_xlabel("east [km]")
    ax.set_ylabel("north [km]")
    ax.set_zlabel("up [km]")
    ax.set_title(
        f"scenario {sc.scenario_id}: red = lands in a protected zone\n{_wind_label(sc.wind)}"
    )
    ax.legend(loc="upper left", fontsize="small")
    _show(fig, save)


def plot_simulation(result: SimulationResult, save: Path | None = None) -> None:
    """3D plot of a full closed-loop simulation (threats, interceptors, hits)."""
    sc = result.scenario
    world = result.world
    intercepted = result.intercepted_ids

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(projection="3d")
    km = 1e-3

    theta = np.linspace(0, 2 * math.pi, 100)
    for z in sc.config.zones:
        ax.plot(
            (z.center[0] + z.radius * np.sin(theta)) * km,
            (z.center[1] + z.radius * np.cos(theta)) * km,
            0,
            color="tab:green",
        )
        ax.text(z.center[0] * km, z.center[1] * km, 0, z.name, color="tab:green")

    for rec in sc.threats:
        body = world.threats[rec.target_id]
        pos = body.trajectory.pos * km
        if rec.target_id in intercepted:
            color = "tab:orange"
            status = "hit"
        elif rec.is_threat:
            color = "tab:red"
            status = "impact"
        else:
            color = "tab:blue"
            status = "safe"
        ax.plot(*pos.T, color=color, label=f"#{rec.target_id} {rec.threat.kind} ({status})")
        marker = "*" if rec.target_id in intercepted else "x"
        ax.scatter(*pos[-1], marker=marker, s=90 if marker == "*" else 60, color=color)

    for idx, ic in enumerate(world.interceptors.values()):
        pos = ic.trajectory.pos * km
        ax.plot(
            *pos.T,
            color="tab:cyan",
            ls="--",
            lw=1.2,
            label="interceptor" if idx == 0 else None,
        )

    _rotating_compass(fig, ax, sc.wind, (0.78, 0.04, 0.18, 0.18))

    hits = sum(e.hit for e in result.events)
    ax.set_xlabel("east [km]")
    ax.set_ylabel("north [km]")
    ax.set_zlabel("up [km]")
    ax.set_title(
        f"simulation (scenario {sc.scenario_id}): "
        f"{len(result.commands)} shots, {hits} hits\n{_wind_label(sc.wind)}"
    )
    ax.legend(loc="upper left", fontsize="small")
    _show(fig, save)


def animate_simulation(
    result: SimulationResult,
    *,
    speed: float = 5.0,
    fps: int = 30,
    save: Path | None = None,
) -> None:
    """3D playback animation of a completed simulation."""
    sc = result.scenario
    world = result.world
    intercepted = result.intercepted_ids
    km = 1e-3

    all_trajs = [b.trajectory for b in world.threats.values()] + [
        b.trajectory for b in world.interceptors.values()
    ]
    t_end = max(float(tr.t[-1]) for tr in all_trajs)
    all_pos = np.vstack([tr.pos for tr in all_trajs]) * km

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(projection="3d")

    theta = np.linspace(0, 2 * math.pi, 100)
    for z in sc.config.zones:
        ax.plot(
            (z.center[0] + z.radius * np.sin(theta)) * km,
            (z.center[1] + z.radius * np.cos(theta)) * km,
            0,
            color="tab:green",
        )
        ax.text(z.center[0] * km, z.center[1] * km, 0, z.name, color="tab:green")

    threat_artists = []
    for rec in sc.threats:
        tr = world.threats[rec.target_id].trajectory
        color = (
            "tab:orange"
            if rec.target_id in intercepted
            else ("tab:red" if rec.is_threat else "tab:blue")
        )
        (trail,) = ax.plot([], [], [], color=color, label=f"#{rec.target_id} {rec.threat.kind}")
        (head,) = ax.plot([], [], [], marker="o", ms=5, color=color, ls="")
        threat_artists.append((tr, trail, head))

    ic_artists = []
    for idx, ic in enumerate(world.interceptors.values()):
        tr = ic.trajectory
        (trail,) = ax.plot(
            [], [], [], color="tab:cyan", ls="--", lw=1.2, label="interceptor" if idx == 0 else None
        )
        (head,) = ax.plot([], [], [], marker="o", ms=4, color="tab:cyan", ls="")
        ic_artists.append((tr, trail, head))

    hit_events = [e for e in result.events if e.hit]
    hit_artists = [
        (e.time, e.point * km, ax.plot([], [], [], marker="*", ms=10, color="tab:orange", ls="")[0])
        for e in hit_events
    ]

    pad = 1.0
    ax.set_xlim(all_pos[:, 0].min() - pad, all_pos[:, 0].max() + pad)
    ax.set_ylim(all_pos[:, 1].min() - pad, all_pos[:, 1].max() + pad)
    ax.set_zlim(0.0, max(all_pos[:, 2].max() * 1.1, 1.0))
    ax.set_xlabel("east [km]")
    ax.set_ylabel("north [km]")
    ax.set_zlabel("up [km]")
    ax.legend(loc="upper left", fontsize="small")
    _rotating_compass(fig, ax, sc.wind, (0.78, 0.04, 0.18, 0.18))
    title = ax.set_title("")

    dt_frame = speed / fps
    n_frames = max(1, int(math.ceil(t_end / dt_frame)) + 1)

    def update(frame: int) -> None:
        t = min(frame * dt_frame, t_end)
        for tr, trail, head in threat_artists + ic_artists:
            if t < tr.t[0]:
                trail.set_data_3d([], [], [])
                head.set_data_3d([], [], [])
                continue
            i = int(np.searchsorted(tr.t, t, side="right"))
            pts = tr.pos[:i] * km
            trail.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
            if t <= tr.t[-1]:
                head.set_data_3d([pts[-1, 0]], [pts[-1, 1]], [pts[-1, 2]])
            else:
                head.set_data_3d([], [], [])

        for hit_t, pt, marker in hit_artists:
            if t >= hit_t:
                marker.set_data_3d([pt[0]], [pt[1]], [pt[2]])
            else:
                marker.set_data_3d([], [], [])

        title.set_text(
            f"simulation (scenario {sc.scenario_id})  t = {t:.1f} / {t_end:.1f} s  "
            f"({speed:g}x)\n{_wind_label(sc.wind)}"
        )

    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000 / fps, repeat=False)
    if save:
        anim.save(save, fps=fps)
    else:
        plt.show()


def plot_threat(threat: Ballistic, save: Path | None = None) -> None:
    km = 1e-3
    traj = threat.fly()
    calm = replace(threat, wind=np.zeros(3)).fly()
    t = traj.t - threat.launch_time
    rocket = isinstance(threat, Rocket)

    v_rel = traj.vel - threat.wind
    speed = np.linalg.norm(traj.vel, axis=1)
    airspeed = np.linalg.norm(v_rel, axis=1)
    mach = airspeed / SPEED_OF_SOUND
    cd = np.array([threat.cd_at(v) for v in v_rel])
    mass = np.array([threat.mass_at(ti) for ti in t])
    drag = np.array(
        [
            np.linalg.norm(drag_acceleration(v, air_density(z), c, threat.area, m))
            for v, z, c, m in zip(v_rel, traj.pos[:, 2], cd, mass, strict=True)
        ]
    )
    thrust = (
        np.where(t < threat.burn_time, threat.thrust / mass, 0.0) if rocket else np.zeros_like(t)
    )

    fig = plt.figure(figsize=(16, 9))
    fig.suptitle(
        f"{threat.kind}: cd={threat.cd:.2f}, m={threat.mass:.1f} kg, {_wind_label(threat.wind)}"
    )

    ax = fig.add_subplot(2, 3, 1, projection="3d")
    ax.plot(*(traj.pos * km).T, color="tab:red", label="with wind")
    ax.plot(*(calm.pos * km).T, color="tab:gray", ls="--", label="same aim, no wind")
    ax.set_xlabel("east [km]")
    ax.set_ylabel("north [km]")
    ax.set_zlabel("up [km]")
    ax3d = ax
    ax.legend(fontsize="small")

    ax = fig.add_subplot(2, 3, 2)
    ax.plot(traj.pos[:, 0] * km, traj.pos[:, 1] * km, color="tab:red", label="with wind")
    ax.plot(
        calm.pos[:, 0] * km,
        calm.pos[:, 1] * km,
        color="tab:gray",
        ls="--",
        label="same aim, no wind",
    )
    ax.scatter(*traj.impact_point[:2] * km, marker="x", color="tab:red")
    ax.scatter(*calm.impact_point[:2] * km, marker="x", color="tab:gray")
    drift = float(np.linalg.norm(traj.impact_point - calm.impact_point))
    ax.set_title(f"top view, impact shift {drift:.0f} m")
    ax.set_xlabel("east [km]")
    ax.set_ylabel("north [km]")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(fontsize="small", loc="lower right")
    _wind_compass(ax, threat.wind)

    ax = fig.add_subplot(2, 3, 3)
    ground = np.hypot(*(traj.pos[:, :2] - threat.launch_point[:2]).T)
    ax.plot(ground * km, traj.pos[:, 2] * km, color="tab:red")
    ax.set_title("side view")
    ax.set_xlabel("ground distance [km]")
    ax.set_ylabel("altitude [km]")

    ax = fig.add_subplot(2, 3, 4)
    ax.plot(t, speed, label="|v| ground")
    ax.plot(t, airspeed, ls="--", label="|v - w| air")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("speed [m/s]")
    ax.legend(fontsize="small", loc="upper right")
    tw = ax.twinx()
    tw.plot(t, mach, color="tab:purple", alpha=0.6)
    tw.axhline(1.0, color="tab:purple", ls=":", lw=1)
    tw.set_ylabel("Mach", color="tab:purple")
    ax.set_title("speed and Mach")

    ax = fig.add_subplot(2, 3, 5)
    ax.plot(t, cd, color="tab:orange")
    ax.set_title("Cd(M)")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("Cd")

    ax = fig.add_subplot(2, 3, 6)
    ax.plot(t, np.full_like(t, np.linalg.norm(GRAVITY)), label="gravity")
    ax.plot(t, drag, label="drag")
    if rocket:
        ax.plot(t, thrust, label="thrust")
    ax.set_yscale("log")
    ax.set_title("acceleration magnitudes")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("[m/s²]")
    ax.legend(fontsize="small")

    if rocket:
        for a in fig.axes[3:]:
            a.axvline(threat.burn_time, color="k", ls=":", lw=1)

    fig.tight_layout()
    pos = ax3d.get_position()
    _rotating_compass(fig, ax3d, threat.wind, (pos.x0 - 0.02, pos.y1 - 0.1, 0.1, 0.1))
    _show(fig, save)
