"""What precedes a fall: commands, base motion and obstacle distances from an eval trace.

Compares the last ``--window`` seconds before every fall with all windows of the
same length from episodes that did not fall.

    pixi run python scripts/splat/analyze_falls.py \
        research/warehouse/fall_analysis/policym3450_dynamic_trace.npz --out research/warehouse/fall_analysis/falls
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "research"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warehouse_knobs as K  # noqa: E402
from plot_results import boxplot  # noqa: E402
from plotting import figsize, save_figure, thesis_style  # noqa: E402


def episodes(tr) -> dict[int, dict[str, np.ndarray]]:
    """Per eval row, its step series (the row's env column while it held that row)."""
    row = tr["row"]
    keys = [k for k in ("action", "vel", "yaw_rate", "tilt", "box_dist", "dyn_dist", "goal_dist", "yaw_err") if k in tr]
    out = {}
    for r in np.unique(row[row >= 0]):
        t, e = np.nonzero(row == r)
        out[int(r)] = {k: tr[k][t, e] for k in keys}
    return out


def features(ep: dict[str, np.ndarray], dt: float) -> dict[str, np.ndarray]:
    """Per-step quantities; commands are clipped as the action term does."""
    cmd = np.clip(ep["action"], K.CMD_CLIP_MIN, K.CMD_CLIP_MAX)
    dcmd = np.vstack([np.zeros((1, 3)), np.diff(cmd, axis=0)])
    return {
        "cmd_vx": cmd[:, 0], "cmd_vy": np.abs(cmd[:, 1]), "cmd_wz": np.abs(cmd[:, 2]),
        "dcmd": np.linalg.norm(dcmd, axis=1) / dt,
        "raw_over": np.abs(ep["action"] - cmd).sum(1),
        "track_err": np.linalg.norm(ep["vel"] - cmd[:, :2], axis=1),
        "yaw_rate": np.abs(ep["yaw_rate"]),
        "tilt_deg": np.degrees(ep["tilt"]),
        "box_dist": ep["box_dist"], "dyn_dist": ep["dyn_dist"],
        **({"goal_dist": ep["goal_dist"], "yaw_err_deg": np.degrees(np.abs(ep["yaw_err"]))} if "goal_dist" in ep else {}),
    }


LABELS = {
    "cmd_vx": "forward cmd [m/s]", "cmd_vy": "|lateral cmd| [m/s]", "cmd_wz": "|yaw cmd| [rad/s]",
    "dcmd": "|Δcmd| / dt [1/s²]", "track_err": "tracking error [m/s]", "yaw_rate": "|yaw rate| [rad/s]",
    "tilt_deg": "tilt [deg]", "box_dist": "nearest box [m]", "dyn_dist": "nearest moving [m]",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--window", type=float, default=2.0, help="seconds before the fall")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tr = np.load(args.trace)
    dt = float(tr["step_dt"])
    names = list(tr["outcome_names"])
    outcome = tr["outcome"]
    w = max(1, int(round(args.window / dt)))
    eps = episodes(tr)

    fall_w, other_w, fall_len, fall_rows = [], [], [], []
    for r, ep in eps.items():
        if outcome[r] < 0:
            continue
        f = features(ep, dt)
        n = len(f["cmd_vx"])
        if names[outcome[r]] == "fall":
            fall_rows.append(r)
            fall_len.append(n * dt)
            fall_w.append({k: v[-w:] for k, v in f.items()})
        else:
            other_w += [{k: v[s:s + w] for k, v in f.items()} for s in range(0, n - w + 1, w)]

    def pooled(ws, k, red):
        return np.array([red(x[k]) for x in ws])

    reducers = {"cmd_vx": np.mean, "cmd_vy": np.mean, "cmd_wz": np.mean, "dcmd": np.max, "track_err": np.max,
                "yaw_rate": np.max, "tilt_deg": lambda x: x[0], "box_dist": np.min, "dyn_dist": np.min}
    summary = {"episodes": int((outcome >= 0).sum()), "falls": len(fall_w), "window_s": w * dt,
               "fall_time_s": sorted(round(x, 1) for x in fall_len), "fall_rows": fall_rows, "features": {}}
    for k, red in reducers.items():
        a, b = pooled(fall_w, k, red), pooled(other_w, k, red)
        summary["features"][k] = {"fall_median": float(np.median(a)) if len(a) else None,
                                  "other_median": float(np.median(b)), "other_p90": float(np.percentile(b, 90))}
    summary["falls_near_moving_lt_0.6m"] = int(sum(x["dyn_dist"].min() < 0.6 for x in fall_w))
    summary["falls_near_box_lt_0.3m"] = int(sum(x["box_dist"].min() < 0.3 for x in fall_w))
    summary["falls_in_first_3s"] = int(sum(t <= 3.0 for t in fall_len))
    if "goal_dist" in fall_w[0] if fall_w else False:
        summary["fall_goal_dist_m"] = sorted(round(float(x["goal_dist"][-1]), 2) for x in fall_w)
        summary["falls_within_1m_of_goal"] = int(sum(x["goal_dist"][-1] < 1.0 for x in fall_w))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    thesis_style()
    keys = list(reducers)
    fig, axes = plt.subplots(3, 3, figsize=figsize("thesis", 0.95))
    for ax, k in zip(axes.flat, keys):
        a, b = pooled(fall_w, k, reducers[k]), pooled(other_w, k, reducers[k])
        if k in ("box_dist", "dyn_dist"):
            a, b = np.minimum(a, 5.0), np.minimum(b, 5.0)
        boxplot(ax, [b, a], ["no fall", "before fall"], LABELS[k])
    fig.tight_layout()
    save_figure(fig, args.out)

    # tilt and commands over the last 5 s of every fall
    tail = int(round(5.0 / dt))
    fig, axes = plt.subplots(1, 3, figsize=figsize("thesis", 0.36), sharex=True)
    for r in fall_rows:
        f = features(eps[r], dt)
        t = (np.arange(len(f["tilt_deg"])) - len(f["tilt_deg"]) + 1)[-tail:] * dt
        for ax, k in zip(axes, ("tilt_deg", "cmd_vx", "cmd_wz")):
            ax.plot(t, f[k][-tail:], lw=0.7, alpha=0.7)
    for ax, k in zip(axes, ("tilt_deg", "cmd_vx", "cmd_wz")):
        ax.set_xlabel("time to fall [s]")
        ax.set_ylabel(LABELS[k])
    fig.tight_layout()
    save_figure(fig, args.out + "_series")


if __name__ == "__main__":
    main()
