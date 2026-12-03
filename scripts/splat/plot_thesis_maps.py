"""Thesis figures built from evaluation outputs (after Miki 2025, figs. 4.4, 3.5 and 5.2).

  heatmap   success by route length and traffic condition (360-route CSVs)
  routes    top-down map of the 120 evaluation routes coloured by outcome (eval_nav.py --trace)
  chain     top-down map of one chained-goal run with events (eval_nav.py --waypoints --trace)
  belief    camera / memory / hazard frames of the chained run with a time plot below

Run: python scripts/splat/plot_thesis_maps.py heatmap routes chain belief [--lang uk|en|both]
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
EV = REPO / "research/warehouse/final_eval"
OUT = REPO / "research/zapyska/figures"
TRACE = EV / "isaac10_trace"
SCENE = REPO / "assets/scenes/linden_warehouse"

C = {"success": "#3C9D5D", "collision": "#D9534F", "fall": "#8E44AD", "timeout": "#E8A33D"}
T = {
    "uk": {
        "len": "Шляхова відстань старту, м", "n": "n", "succ": "Успіх, %",
        "conds": ["SONIC, без людей і AMR", "SONIC, агенти далі", "SONIC, еталонний набір", "Isaac Lab, еталонний набір"],
        "out": {"success": "успіх", "collision": "зіткнення", "fall": "падіння", "timeout": "вичерпання часу"},
        "goal": "ціль", "start": "старт", "path": "шлях робота", "agent": "люди / AMR", "box": "ящики",
        "x": "x, м", "y": "y, м", "t": "час, с", "vx": "команда vx, м/с", "dyn": "до людини / AMR, м",
        "gd": "до цілі, м", "haz": "макс. небезпека попереду", "reach": "ціль {}", "reset": "перезапуск",
    },
    "en": {
        "len": "Route distance at start, m", "n": "n", "succ": "Success, %",
        "conds": ["SONIC, no people or AMR", "SONIC, agents farther", "SONIC, reference set", "Isaac Lab, reference set"],
        "out": {"success": "success", "collision": "collision", "fall": "fall", "timeout": "timeout"},
        "goal": "goal", "start": "start", "path": "robot path", "agent": "people / AMR", "box": "boxes",
        "x": "x, m", "y": "y, m", "t": "time, s", "vx": "command vx, m/s", "dyn": "to person / AMR, m",
        "gd": "to goal, m", "haz": "max hazard ahead", "reach": "goal {}", "reset": "restart",
    },
}


def rows(pattern: str) -> list[dict]:
    out = []
    for f in sorted(EV.glob(pattern)):
        out += list(csv.DictReader(open(f)))
    return out


def save(fig, name: str, lang: str) -> None:
    stem = name if lang == "uk" else f"{name}_en"
    fig.savefig(OUT / f"{stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(OUT / f"{stem}.png")


def heatmap(lang: str) -> None:
    t = T[lang]
    sets = [rows("sonic22_static/policy_m22_static_s1?_episodes.csv"), rows("sonic22_fair/policy_m22_fair_s1?_episodes.csv"),
            rows("sonic22/policy_m22_s1?_episodes.csv"), rows("compare16/policy_m3550_deploy_s1?_episodes.csv")]
    edges = [2, 4, 6, 8, 10, 12, 17]
    succ = np.full((len(sets), len(edges) - 1), np.nan)
    n = np.zeros_like(succ, dtype=int)
    for i, rs in enumerate(sets):
        L = np.array([float(r["start_geodesic_m"]) for r in rs])
        ok = np.array([r["outcome"] == "success" for r in rs])
        for j in range(len(edges) - 1):
            m = (L >= edges[j]) & (L < edges[j + 1])
            n[i, j] = m.sum()
            if m.sum():
                succ[i, j] = 100 * ok[m].mean()
    fig, ax = plt.subplots(figsize=(8.2, 3.0))
    im = ax.imshow(succ, cmap="RdYlGn", vmin=30, vmax=100, aspect="auto")
    for i in range(succ.shape[0]):
        for j in range(succ.shape[1]):
            if n[i, j]:
                ax.text(j, i, f"{succ[i, j]:.0f}\n{t['n']}={n[i, j]}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(edges) - 1), [f"{a}–{b}" for a, b in zip(edges[:-1], edges[1:])])
    ax.set_yticks(range(len(sets)), t["conds"])
    ax.set_xlabel(t["len"])
    ax.axhline(2.5, color="k", lw=1.2)
    fig.colorbar(im, ax=ax, label=t["succ"], fraction=0.035, pad=0.02)
    save(fig, "heatmap_length", lang)


def load_map():
    """Free-space grid of the scene (True = walkable) with its origin and resolution."""
    d = np.load(SCENE / "navfields.npz")
    free = d["fields"][0] < 999.0
    origin, res = d["origin"].astype(float)[:2], float(d["res"])
    return free, origin, res


def draw_map(ax, lang: str) -> None:
    free, origin, res = load_map()
    H, W = free.shape
    ax.imshow(~free.T, origin="lower", cmap="Greys", vmin=0, vmax=2.2,
              extent=(origin[0], origin[0] + H * res, origin[1], origin[1] + W * res))
    ax.set_aspect("equal")
    ax.set_xlabel(T[lang]["x"])
    ax.set_ylabel(T[lang]["y"])


def routes(lang: str) -> None:
    t = T[lang]
    z = np.load(TRACE / "policy_i10_s11_trace.npz")
    row, xy, outcome, names = z["row"], z["xy"], z["outcome"], list(z["outcome_names"])
    gxy = z["goal_xy"]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    draw_map(ax, lang)
    seen = set()
    for e in range(row.shape[1]):
        r = row[:, e]
        for k in np.unique(r[r >= 0]):
            if k >= len(outcome) or outcome[k] < 0:
                continue
            m = r == k
            name = names[outcome[k]]
            key = {"time_out": "timeout"}.get(name, name)
            col = C.get(key, "#888")
            p = xy[m, e]
            ax.plot(p[:, 0], p[:, 1], color=col, lw=1.0, alpha=0.75,
                    label=t["out"].get(key) if key not in seen else None)
            seen.add(key)
            ax.plot(*p[0], "o", ms=2.5, color="k")
            ax.plot(*gxy[m, e][-1], "*", ms=6, color=col, mec="k", mew=0.4)
            if key in ("collision", "fall"):
                ax.plot(*p[-1], "x", ms=6, color=col, mew=1.6)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    save(fig, "routes_map", lang)


def chain_events(z, log):
    steps = [e for e in log if "step" in e]
    return steps


def chain(lang: str) -> None:
    t = T[lang]
    z = np.load(TRACE / "policy_i10_wp3_wp_trace.npz")
    log = json.load(open(TRACE / "policy_i10_wp3_waypoints.json"))["log"]
    xy, gxy, box_xy, box_on, dyn = z["xy"], z["goal_xy"], z["box_xy"], z["box_on"], z["dynamic"][0]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    draw_map(ax, lang)
    starts = [0] + [e["step"] for e in log if e["outcome"] not in ("reached", "timeout")]
    seg_ends = starts[1:] + [len(xy)]
    cmap = plt.get_cmap("viridis")
    for a, b in zip(starts, seg_ends):
        tt = np.arange(a, b) / len(xy)
        ax.scatter(xy[a:b, 0], xy[a:b, 1], c=cmap(tt), s=2, lw=0)
    stat = box_on & ~dyn[None, :]
    for k in range(box_xy.shape[1]):
        if dyn[k]:
            on = box_on[:, k]
            p = np.where(on[:, None], box_xy[:, k], np.nan)
            jump = np.r_[False, np.linalg.norm(np.diff(box_xy[:, k], axis=0), axis=1) > 0.5]
            p[jump] = np.nan
            ax.plot(p[:, 0], p[:, 1], color="#5B9BD5", lw=0.6, alpha=0.5)
    first = {}
    for s in range(0, len(xy), 25):
        for k in np.nonzero(stat[s])[0]:
            first.setdefault((round(box_xy[s, k, 0], 1), round(box_xy[s, k, 1], 1)), 1)
    if first:
        b = np.array(list(first))
        ax.plot(b[:, 0], b[:, 1], "s", ms=3.5, color="#8B6B4A", alpha=0.7, label=t["box"])
    ax.plot([], [], color="#5B9BD5", lw=1, label=t["agent"])
    n = 0
    for e in log:
        s = min(e.get("step", 0), len(xy) - 1)
        if e["outcome"] == "reached":
            n += 1
            ax.plot(*gxy[max(s - 1, 0)], "*", ms=13, color="#F2C744", mec="k", mew=0.7)
            ax.annotate(str(n), gxy[max(s - 1, 0)], textcoords="offset points", xytext=(6, 5), fontsize=9, weight="bold")
        elif e["outcome"] != "timeout":
            ax.plot(*xy[max(s - 1, 0)], "X", ms=9, color="#D9534F", mec="k", mew=0.5)
    ax.plot(*xy[0], "o", ms=8, color="w", mec="k", label=t["start"])
    ax.plot([], [], "*", ms=11, color="#F2C744", mec="k", label=t["goal"])
    ax.plot([], [], "X", ms=8, color="#D9534F", mec="k", label=t["reset"])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, len(xy) * float(z["step_dt"])))
    fig.colorbar(sm, ax=ax, label=t["t"], fraction=0.025, pad=0.01)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    save(fig, "chain_map", lang)


def belief(lang: str, frames: list[int] | None = None) -> None:
    import cv2

    t = T[lang]
    z = np.load(TRACE / "policy_i10_wp3_wp_trace.npz")
    dt = float(z["step_dt"])
    xy, box_xy, box_on, dyn, act = z["xy"], z["box_xy"], z["box_on"], z["dynamic"][0], z["action"]
    d = np.linalg.norm(box_xy - xy[:, None, :], axis=-1)
    d_dyn = np.where(box_on & dyn[None, :], d, 99).min(1)
    gd = np.linalg.norm(z["goal_xy"] - xy, axis=1)
    if frames is None:
        close = np.nonzero(d_dyn < 2.5)[0]
        enc = close[0] if len(close) else len(xy) // 3
        frames = [max(enc - 15, 0), enc, min(enc + 10, len(xy) - 1), min(enc + 25, len(xy) - 1)]
    cap = cv2.VideoCapture(str(TRACE / "policy_i10_wp3.mp4"))
    imgs = []
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        imgs.append(im[:252, :, ::-1] if ok else np.zeros((252, 952, 3), np.uint8))
    letters = "abcdefgh" if lang == "en" else "абвгдежз"
    fig = plt.figure(figsize=(11, 7.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.5], hspace=0.22, wspace=0.03)
    for i, (f, im) in enumerate(zip(frames, imgs)):
        a = fig.add_subplot(gs[i // 2, i % 2])
        a.imshow(im)
        a.set_axis_off()
        a.set_title(f"({letters[i]}) {f * dt:.1f} s", fontsize=9)
    a = fig.add_subplot(gs[2, :])
    tt = np.arange(len(xy)) * dt
    lo, hi = max(frames[0] - 25, 0), min(frames[-1] + 40, len(xy))
    a.plot(tt[lo:hi], act[lo:hi, 0], color="#2E6DB4", label=t["vx"])
    a.plot(tt[lo:hi], np.minimum(d_dyn[lo:hi], 6) / 6, color="#D9534F", label=t["dyn"] + " / 6")
    if "hazard" in z.files and z["hazard"].shape[-1] > 1:
        hz = z["hazard"].reshape(len(xy), -1)
        H = int(round(np.sqrt(hz.shape[1] / (2 if hz.shape[1] > 256 else 1))))
        hz = hz[:, : H * H].reshape(len(xy), H, H)
        ahead = hz[:, : H // 2, H // 2 - 2:H // 2 + 2].max(axis=(1, 2))
        a.plot(tt[lo:hi], ahead[lo:hi], color="#8E44AD", label=t["haz"])
    a.plot(tt[lo:hi], np.minimum(gd[lo:hi], 10) / 10, color="#3C9D5D", ls="--", label=t["gd"] + " / 10")
    for i, f in enumerate(frames):
        a.axvline(f * dt, color="k", lw=0.6, ls=":")
        a.text(f * dt, 1.05, f"({letters[i]})", ha="center", fontsize=8)
    a.set_xlim(tt[lo], tt[hi - 1])
    a.set_ylim(-0.25, 1.15)
    a.set_xlabel(t["t"])
    a.legend(loc="lower left", fontsize=8, ncol=4, framealpha=0.9)
    a.grid(alpha=0.3)
    save(fig, "belief_strip", lang)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("figs", nargs="+", choices=["heatmap", "routes", "chain", "belief"])
    ap.add_argument("--lang", default="both", choices=["uk", "en", "both"])
    ap.add_argument("--frames", type=int, nargs="*")
    a = ap.parse_args()
    for lang in ["uk", "en"] if a.lang == "both" else [a.lang]:
        for f in a.figs:
            belief(lang, a.frames) if f == "belief" else globals()[f](lang)
