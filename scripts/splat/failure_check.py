"""Classify failed evaluation episodes by whether a crash-free finish was possible.

python scripts/splat/failure_check.py final_eval/layouts _isaac_realistic_s11 [_isaac_realistic_s12 ...]
"""
import csv, sys, collections
import numpy as np

from scipy import ndimage

HALF_FOV = np.radians(45.0)
NAV = np.load("assets/scenes/linden_warehouse/navfields.npz")
ORIG, RES, FREE = NAV["origin"][:2], float(NAV["res"]), NAV["free"]
CX, CY = np.meshgrid(ORIG[0] + (np.arange(FREE.shape[0]) + 0.5) * RES, ORIG[1] + (np.arange(FREE.shape[1]) + 0.5) * RES, indexing="ij")


def passable(start, goal, obj_xy, obj_on, k, robot_r=0.35, obj_r=0.3):
    """Whether a disc of ``robot_r`` still gets from ``start`` to ``goal`` with every object as a disc of ``obj_r``
    (the hit one included) -- the scan free map is already inflated for the robot."""
    ok = FREE.copy()
    for j in np.where(obj_on)[0]:
        ok &= (CX - obj_xy[j, 0]) ** 2 + (CY - obj_xy[j, 1]) ** 2 > (robot_r + obj_r) ** 2
    lab, _ = ndimage.label(ok)
    cell = lambda p: tuple(np.clip(((p - ORIG) / RES).astype(int), 0, np.array(FREE.shape) - 1))
    a, b = lab[cell(start)], lab[cell(goal)]
    if a == 0:
        a = np.bincount(lab[max(cell(start)[0]-5, 0):cell(start)[0]+6, max(cell(start)[1]-5, 0):cell(start)[1]+6].ravel(), minlength=2)[1:].argmax() + 1
    if b == 0:
        b = np.bincount(lab[max(cell(goal)[0]-8, 0):cell(goal)[0]+9, max(cell(goal)[1]-8, 0):cell(goal)[1]+9].ravel(), minlength=2)[1:].argmax() + 1
    return bool(a == b)
d, tags = sys.argv[1], sys.argv[2:]
cnt, total, rows_out = collections.Counter(), 0, []
for tag in tags:
    z = np.load(f"{d}/policy{tag}_trace.npz")
    eps = list(csv.DictReader(open(f"{d}/policy{tag}_episodes.csv")))
    total += len(eps)
    row, xy, yaw, bx, don, son, vel = z["row"], z["xy"], z["yaw"], z["box_xy"], z["dyn_on"], z["box_on"], z["vel"]
    dt = float(z["step_dt"])
    for ep in eps:
        if ep["outcome"] == "success":
            continue
        r = int(ep["row"])
        hit = np.argwhere(row == r)
        if len(hit) == 0:
            continue
        e = hit[0, 1]; ts = hit[hit[:, 1] == e, 0]; t1 = ts.max()
        rel = bx[t1, e] - xy[t1, e]; dist = np.linalg.norm(rel, axis=-1)
        speed = np.linalg.norm(vel[t1, e])
        what = ep["hit_with"] or ""
        if ep["outcome"] == "collision" and what in ("person", "amr"):
            k = np.where(don[t1, e], dist, 1e9).argmin()
            seen = []
            for t in range(max(ts.min(), t1 - int(5 / dt)), t1 + 1):
                v = bx[t, e, k] - xy[t, e]
                b = np.arctan2(v[1], v[0]) - yaw[t, e]; b = (b + np.pi) % (2 * np.pi) - np.pi
                if don[t, e, k] and abs(b) < HALF_FOV and np.linalg.norm(v) < 8: seen.append(t)
            warn = (t1 - min(seen)) * dt if seen else 0.0
            # closing speeds over the last second before contact (at contact both have stopped)
            t0 = max(ts.min(), t1 - int(1.0 / dt))
            u = bx[t0, e, k] - xy[t0, e]; u = u / max(np.linalg.norm(u), 1e-6)
            rc = float(np.dot(xy[t1, e] - xy[t0, e], u)) / max((t1 - t0) * dt, dt)
            ac = float(np.dot(bx[t0, e, k] - bx[t1, e, k], u)) / max((t1 - t0) * dt, dt)
            speed = np.linalg.norm(xy[t1, e] - xy[t0, e]) / max((t1 - t0) * dt, dt)
            room = passable(xy[t0, e], z["goal_xy"][t1, e], bx[t1, e], don[t1, e] | son[t1, e], k)
            if warn < 0.8:
                cat = "dyn: came from outside camera view (<0.8 s warning)"
            elif speed < 0.15 or rc < 0.1:
                cat = "dyn: robot (near) still, agent walked into it"
            elif ac > 0.3 and warn < 2.0:
                cat = "dyn: seen 0.8-2 s ahead, both closing (hard)"
            else:
                cat = "dyn: seen >=2 s ahead and robot drove in (avoidable)"
            if "avoidable" in cat and not room:
                cat = "dyn: person/AMR blocks the only way (wait needed)"
            info = f"warn {warn:.1f}s robot {rc:.2f} agent {ac:.2f} m/s room {room}"
        elif ep["outcome"] == "collision":
            k = np.where(son[t1, e], dist, 1e9).argmin()
            if what == "rack":
                cat = "static: rack swipe (route exists)"
            else:
                v = rel[k]; b = (np.arctan2(v[1], v[0]) - yaw[t1, e] + np.pi) % (2 * np.pi) - np.pi
                cat = "static: box out of view (blind-zone swipe)" if abs(b) > HALF_FOV else "static: box in view (avoidable)"
            info = f"{what} speed {speed:.2f}"
        elif ep["outcome"] == "fall":
            near = np.where(don[t1, e] | son[t1, e], dist, 1e9).min()
            yr = np.abs(z["yaw_rate"][ts, e]).max()
            cat = "fall: next to obstacle (<0.6 m, likely contact)" if near < 0.6 else "fall: open floor (walker)"
            info = f"near {near:.2f} m, max yaw rate {yr:.2f}"
        else:
            gd = float(ep["final_geodesic_m"])
            near = np.where(don[t1, e], dist, 1e9).min()
            cat = "timeout: at goal, docking" if gd < 0.6 else ("timeout: person in the way" if near < 1.5 else "timeout: stuck/hesitant")
            info = f"left {gd:.1f} m"
        cnt[cat] += 1
        rows_out.append((tag, r, ep["outcome"], cat, info))
for t in rows_out: print(*t, sep=" | ")
print(f"\n{sum(cnt.values())} failures of {total} episodes")
for c, n in sorted(cnt.items()): print(f"{n:4d}  {100 * n / total:5.1f} %  {c}")
