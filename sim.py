from dataclasses import replace

import numpy as np

from strawdome.threats import make_threat

rng = np.random.default_rng(0)
for kind in ["mortar", "rocket_short", "rocket_long"]:
    threat = make_threat(kind, rng, aim_point=np.zeros(3))
    t0 = replace(threat, heading=0.0)
    t1 = replace(t0, wind=np.array([10.0, 0.0, 0.0]))  # wieje na wschód
    for th in [t0, t1]:
        traj = th.fly()
        speed = np.linalg.norm(traj.vel, axis=1)
        i = speed.argmax()
        print(
            f"{kind:13s} v_max={speed[i]:6.1f} m/s  M={speed[i] / 340:.2f}  t={traj.t[i] - th.launch_time:.2f} s"
        )
        print(traj.impact_point)
