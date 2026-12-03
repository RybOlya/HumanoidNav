"""Visualize the training snapshots written by ``HazardPPO`` (``<run>/snapshots/it_<n>.npz``).

Per snapshot and robot, an mp4 of the rollout (24 nav steps = 4.8 s), forward = up, robot's left = left:
    camera | BEV memory (camera colours, or 3 feature channels; dark = unseen) |
    hazard head p(obstacle) with the true occupancy outlined (white) and the shield's stop distance (cyan) |
    local map (8 m, north up): racks and walls, path, goal, boxes and people (red) | text: commands, reward
plus ``hazard_over_training.pdf``: hazard-head precision / recall on seen cells, mean predicted occupancy
and the shield's intervention rate over the snapshots.

    pixi run isaacsim-python scripts/splat/plot_snapshots.py --run logs/rsl_rl/g1_warehouse_nav/<run> [--every 4]
"""

import argparse
import glob
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--run", required=True, help="run directory with snapshots/")
parser.add_argument("--every", type=int, default=1, help="video for every n-th snapshot (plots use all)")
parser.add_argument("--robots", type=int, default=4)
parser.add_argument("--scale", type=int, default=4, help="pixels per memory cell (32 cells)")
args = parser.parse_args()

TILE = 32 * args.scale


def ego(grid: np.ndarray) -> np.ndarray:
    """Memory layout (rows +x from behind, cols +y) -> image with forward up and the robot's left on the left."""
    return grid[::-1, ::-1]


def memory_panel(mem: np.ndarray, rgb: np.ndarray | None) -> np.ndarray:
    conf = mem[-2].astype(np.float32)
    if rgb is not None:
        img = rgb.transpose(1, 2, 0).astype(np.float32) / 255.0
    else:
        f = mem[:3].astype(np.float32)
        lo, hi = np.percentile(f, 2), np.percentile(f, 98)
        img = ((f - lo) / max(hi - lo, 1e-6)).clip(0, 1).transpose(1, 2, 0)
    img = img * (0.25 + 0.75 * conf.clip(0, 1))[..., None]
    img = (ego(img)[..., ::-1] * 255).astype(np.uint8)  # RGB -> BGR
    img = cv2.resize(img, (TILE, TILE), interpolation=cv2.INTER_NEAREST)
    _robot_marker(img, 32, 1.0 / 0.125)
    return img


def _robot_marker(img: np.ndarray, cells: int, cells_per_m: float) -> None:
    px = img.shape[0] / cells
    cx, cy = img.shape[1] / 2, img.shape[0] - 1.0 * cells_per_m * px     # 1 m of grid behind the robot
    cv2.circle(img, (int(cx), int(cy)), max(2, int(0.3 * cells_per_m * px)), (0, 200, 0), 1)
    cv2.line(img, (int(cx), int(cy)), (int(cx), int(cy - 0.5 * cells_per_m * px)), (0, 200, 0), 1)


def hazard_panel(prob: np.ndarray, target: np.ndarray | None, free: float | None) -> np.ndarray:
    p = (ego(prob.astype(np.float32)) * 255).astype(np.uint8)
    img = cv2.applyColorMap(p, cv2.COLORMAP_INFERNO)
    img = cv2.resize(img, (TILE, TILE), interpolation=cv2.INTER_NEAREST)
    if target is not None:
        t = cv2.resize(ego(target).astype(np.uint8) * 255, (TILE, TILE), interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(t, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, (255, 255, 255), 1)
    _robot_marker(img, 16, 1.0 / 0.25)
    if free is not None and free < 4.0:
        px_per_m = TILE / 4.0
        y = int(TILE - (1.0 + 0.2 + free) * px_per_m)
        cv2.line(img, (TILE // 2 - 12, y), (TILE // 2 + 12, y), (255, 255, 0), 2)
    return img


def map_panel(d: dict, t: int, r: int) -> np.ndarray:
    size, span = TILE, 8.0
    img = np.full((size, size, 3), 245, np.uint8)
    c = d["robot_xy"][t, r]
    yaw = float(d["robot_yaw"][t, r])
    ppm = size / span

    def px(p):
        q = (p - c) * ppm
        return int(size / 2 + q[0]), int(size / 2 - q[1])

    if "nav_free" in d:
        # scene map (racks, walls) around the robot: map cell (i, j) covers origin + (i, j) * res
        res, org, free = float(d["nav_res"]), d["nav_origin"], d["nav_free"]
        u = (np.arange(size) - size / 2) / ppm
        gx, gy = np.meshgrid(c[0] + u, c[1] - u)
        i = np.floor((gx - org[0]) / res).astype(int)
        j = np.floor((gy - org[1]) / res).astype(int)
        ok = (i >= 0) & (i < free.shape[0]) & (j >= 0) & (j < free.shape[1])
        blocked = ~ok | ~free[i.clip(0, free.shape[0] - 1), j.clip(0, free.shape[1] - 1)]
        img[blocked] = (175, 175, 175)

    if "box_xy" in d:
        for k in range(d["box_xy"].shape[2]):
            if not d["box_active"][t, r, k]:
                continue
            hx, hy = d["box_half"][k, :2]
            a = float(d["box_yaw"][t, r, k])
            R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            corners = (R @ np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]]).T).T + d["box_xy"][t, r, k]
            col = (60, 60, 220) if d["box_dynamic"][k] else (90, 90, 90)
            cv2.fillPoly(img, [np.array([px(q) for q in corners], np.int32)], col)
    path = d["robot_xy"][: t + 1, r]
    for a, b in zip(path[:-1], path[1:]):
        cv2.line(img, px(a), px(b), (200, 120, 0), 2)
    cv2.circle(img, px(d["goal_xy"][t, r]), int(0.5 * ppm), (0, 160, 0), 2)
    cv2.circle(img, px(c), int(0.3 * ppm), (200, 120, 0), -1)
    tip = c + 0.5 * np.array([np.cos(yaw), np.sin(yaw)])
    cv2.line(img, px(c), px(tip), (0, 0, 0), 2)
    return img


def text_panel(d: dict, t: int, r: int, it: int) -> np.ndarray:
    img = np.full((TILE, int(TILE * 1.3), 3), 255, np.uint8)
    s, e = d["action_sampled"][t, r], d["action_executed"][t, r]
    lines = [f"it {it}  robot {r}  t {t * 0.2:.1f} s",
             f"sampled  vx {s[0]:+.2f} vy {s[1]:+.2f} wz {s[2]:+.2f}",
             f"executed vx {e[0]:+.2f} vy {e[1]:+.2f} wz {e[2]:+.2f}",
             f"actual   vx {d['lin_vel_b'][t, r, 0]:+.2f} vy {d['lin_vel_b'][t, r, 1]:+.2f}"]
    if "reward" in d:
        lines.append(f"reward {float(d['reward'][t, r]):+.3f}  done {int(d['done'][t, r])}")
    if "shield_scale" in d:
        lines.append(f"shield scale {float(d['shield_scale'][t, r]):.2f}  free {float(d['shield_free'][t, r]):.2f} m")
    goal_d = float(d["policy_obs"][t, r, 11]) * 5.0
    lines.append(f"goal {goal_d:.2f} m")
    for i, line in enumerate(lines):
        cv2.putText(img, line, (6, 18 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def video(d: dict, path: str, it: int) -> None:
    T, R = d["action_sampled"].shape[:2]
    R = min(R, args.robots)
    frames = []
    for t in range(T):
        rows = []
        for r in range(R):
            tiles = []
            if "camera_rgb" in d:
                cam = d["camera_rgb"][t, r]
                cam = (cam.transpose(1, 2, 0) if cam.shape[0] == 3 else cam)[..., ::-1]
                tiles.append(cv2.resize(np.ascontiguousarray(cam), (int(TILE * cam.shape[1] / cam.shape[0]), TILE)))
            tiles.append(memory_panel(d["memory"][t, r], d["memory_rgb"][t, r] if "memory_rgb" in d else None))
            target = d["hazard_target"][t, r] if "hazard_target" in d else None
            free = float(d["shield_free"][t, r]) if "shield_free" in d else None
            tiles.append(hazard_panel(d["hazard_prob"][t, r], target, free))
            tiles.append(map_panel(d, t, r))
            tiles.append(text_panel(d, t, r, it))
            rows.append(np.concatenate([np.pad(x, ((2, 2), (2, 2), (0, 0)), constant_values=255) for x in tiles], axis=1))
        frames.append(np.concatenate(rows, axis=0))
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 5, (w, h))
    for f in frames:
        out.write(f)
    out.release()
    cv2.imwrite(path.replace(".mp4", "_first.png"), frames[0])


def stats(d: dict) -> dict:
    out = {"iteration": int(d["iteration"])}
    prob = d["hazard_prob"].astype(np.float32)
    if "hazard_target" in d:
        seen = (d["memory"][:, :, -2].astype(np.float32) > 0)
        T, R = seen.shape[:2]
        seen = seen.reshape(T, R, 16, 2, 16, 2).max(axis=(3, 5))
        pred, tgt = prob > 0.5, d["hazard_target"]
        tp = (pred & tgt & seen).sum()
        out["precision"] = tp / max(1, (pred & seen).sum())
        out["recall"] = tp / max(1, (tgt & seen).sum())
        out["occupied_true"] = (tgt & seen).sum() / max(1, seen.sum())
    out["occupied_pred"] = float((prob > 0.5).mean())
    if "shield_scale" in d:
        out["shield_rate"] = float((d["shield_scale"] < 0.99).mean())
    return out


def main() -> None:
    files = sorted(glob.glob(os.path.join(args.run, "snapshots", "it_*.npz")))
    if not files:
        raise SystemExit(f"no snapshots in {args.run}/snapshots")
    out_dir = os.path.join(args.run, "snapshots", "viz")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for i, f in enumerate(files):
        d = dict(np.load(f))
        rows.append(stats(d))
        if i % args.every == 0 or i == len(files) - 1:
            video(d, os.path.join(out_dir, os.path.basename(f).replace(".npz", ".mp4")), int(d["iteration"]))
            print("video", f)

    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.8})
    it = [r["iteration"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.6))
    for key, label in (("precision", "precision"), ("recall", "recall")):
        if key in rows[0]:
            axes[0].plot(it, [r[key] for r in rows], marker="o", ms=3, label=label)
    axes[0].set_title("Hazard head (seen cells, p > 0.5)")
    axes[0].set_ylim(0, 1)
    axes[0].legend(frameon=False)
    axes[1].plot(it, [r["occupied_pred"] for r in rows], marker="o", ms=3, label="predicted")
    if "occupied_true" in rows[0]:
        axes[1].plot(it, [r["occupied_true"] for r in rows], marker="s", ms=3, label="true (seen)")
    axes[1].set_title("Occupied share of the grid")
    axes[1].legend(frameon=False)
    if "shield_rate" in rows[0]:
        axes[2].plot(it, [r["shield_rate"] for r in rows], marker="o", ms=3, color="C3")
    axes[2].set_title("Shield intervention rate")
    for ax in axes:
        ax.set_xlabel("iteration")
        for s in ax.spines.values():
            s.set_visible(True)
        ax.tick_params(direction="in", top=True, right=True)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "hazard_over_training.pdf"))
    fig.savefig(os.path.join(out_dir, "hazard_over_training.png"), dpi=150)
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
