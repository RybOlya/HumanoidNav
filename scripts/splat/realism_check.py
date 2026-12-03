import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
z = np.load("/home/orybe/HumanoidNav/final_eval/isaac10_sfm/policy_cap1.0_s11_trace.npz")
n = np.load("/home/orybe/HumanoidNav/assets/scenes/linden_warehouse/navfields.npz")
o, res = n["origin"][:2], float(n["res"]); cl = n["clearance"]; walk = n["fields"][0] < 999
dt = 0.2; xy, gx, bx, bon, don = z["xy"], z["goal_xy"], z["box_xy"], z["box_on"], z["dyn_on"]
T, E = z["row"].shape
def clr(p):
    ij = ((p - o) / res).astype(int); ij[..., 0] = ij[..., 0].clip(0, cl.shape[0]-1); ij[..., 1] = ij[..., 1].clip(0, cl.shape[1]-1)
    return cl[ij[..., 0], ij[..., 1]]
eps = []
for e in range(E):
    cut = [0] + [t for t in range(1, T) if np.linalg.norm(xy[t, e]-xy[t-1, e]) > 0.6 or np.linalg.norm(gx[t, e]-gx[t-1, e]) > 0.05] + [T]
    for a, b in zip(cut[:-1], cut[1:]):
        if b - a > 10: eps.append((e, a, b))
R = {k: [] for k in ["ratio", "v", "vmed", "clr", "start_goal", "goal_clr", "yawrate", "nbox", "boxdist_route", "pd_min"]}
P = {k: [] for k in ["v", "stop", "clr", "straight", "dr"]}
for e, a, b in eps:
    p = xy[a:b, e]; L = np.linalg.norm(np.diff(p, axis=0), axis=1); L = L[L < 0.6]
    d0 = np.linalg.norm(p[-1]-p[0])
    if d0 > 1: R["ratio"].append(L.sum()/d0)
    v = np.linalg.norm(z["vel"][a:b, e], axis=1); R["v"] += list(v); R["vmed"].append(np.median(v))
    R["clr"] += list(clr(p)); R["start_goal"].append(np.linalg.norm(gx[a, e]-p[0])); R["goal_clr"].append(clr(gx[a, e][None])[0])
    R["yawrate"] += list(np.abs(z["yaw_rate"][a:b, e]))
    st = bon[a, e] & ~don[a, e]; R["nbox"].append(st.sum())
    for k in np.where(st)[0]: R["boxdist_route"].append(np.min(np.linalg.norm(p - bx[a, e, k], axis=1)))
    for k in np.where(don[a, e])[0]:
        q = bx[a:b, e, k]; m = don[a:b, e, k]; q = q[m]
        if len(q) < 10: continue
        s = np.linalg.norm(np.diff(q, axis=0), axis=1)/dt; s = s[s < 3]
        P["v"] += list(s); P["stop"].append((s < 0.1).mean()); P["clr"] += list(clr(q))
        if s.sum()*dt > 2: P["straight"].append(np.linalg.norm(q[-1]-q[0])/(s.sum()*dt))
        P["dr"].append(np.min(np.linalg.norm(q - p[:len(q)][m[:len(p)]] if False else q - p[m][:len(q)], axis=1)))
pc = lambda x, q=(10, 50, 90): np.round(np.percentile(x, q), 2)
print("episodes", len(eps))
print("robot path/straight-line ratio p10/50/90", pc(R["ratio"]))
print("robot speed p10/50/90", pc(R["v"]), "episode median speed p50", pc(R["vmed"], 50))
print("robot clearance to racks p10/50", pc(R["clr"], (1, 10, 50)))
print("robot yaw rate p50/p90/p99", pc(R["yawrate"], (50, 90, 99)))
print("start-goal straight dist p10/50/90", pc(R["start_goal"]))
print("goal clearance p10/50/90", pc(R["goal_clr"]))
print("static boxes per ep p50", pc(R["nbox"], 50), "box min dist to robot path p10/50/90", pc(R["boxdist_route"]))
print("dynamic speed p10/50/90", pc(P["v"]), "stop share p50", pc(P["stop"], 50))
print("dynamic clearance p1/10/50", pc(P["clr"], (1, 10, 50)), "straightness p10/50", pc(P["straight"], (10, 50)))
print("dynamic min dist to robot p10/50/90", pc(P["dr"]))
fig, axs = plt.subplots(2, 3, figsize=(18, 11))
ext = [o[1], o[1]+walk.shape[1]*res, o[0], o[0]+walk.shape[0]*res]
for ax, (e, a, b) in zip(axs.flat, eps[1:60:10]):
    ax.imshow(walk, origin="lower", cmap="gray", alpha=.5, extent=[o[0], o[0]+walk.shape[0]*res, o[1], o[1]+walk.shape[1]*res][:0] or None) if False else None
    ax.imshow(walk.T, origin="lower", cmap="gray", extent=[o[0], o[0]+walk.shape[0]*res, o[1], o[1]+walk.shape[1]*res])
    p = xy[a:b, e]; ax.plot(p[:, 0], p[:, 1], "b-", lw=2, label="robot"); ax.plot(*p[0], "bo")
    ax.plot(*gx[a, e], "g*", ms=18, label="goal")
    for k in range(bx.shape[2]):
        if not (bon[a, e, k] or don[a:b, e, k].any()): continue
        q = bx[a:b, e, k]
        if don[a:b, e, k].any():
            q = q.copy(); q[~don[a:b, e, k]] = np.nan; j = np.linalg.norm(np.diff(q, axis=0), axis=1) > 0.6; q[1:][j] = np.nan
            ax.plot(q[:, 0], q[:, 1], "r-", lw=1.2); ax.plot(*q[0], "r^")
        else: ax.plot(*q[0], "s", color="orange", ms=8)
    c = np.r_[p, gx[a, e][None]]; lo, hi = c.min(0)-4, c.max(0)+4; ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    ax.set_title(f"env {e} steps {a}-{b} ({z['outcome_names'][0] if True else ''})"); ax.set_aspect("equal")
axs.flat[0].legend()
plt.tight_layout(); plt.savefig("/tmp/realism_paths.png", dpi=70)
