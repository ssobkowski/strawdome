import numpy as np

from strawdome.threats import make_threat

rng = np.random.default_rng(0)
for kind in ["mortar", "rocket_short", "rocket_long"]:
    th = make_threat(kind, rng, aim_point=np.zeros(3))
    traj = th.fly()
    speed = np.linalg.norm(traj.vel, axis=1)
    i = speed.argmax()
    print(
        f"{kind:13s} v_max={speed[i]:6.1f} m/s  M={speed[i] / 340:.2f}  t={traj.t[i] - th.launch_time:.2f} s"
    )
