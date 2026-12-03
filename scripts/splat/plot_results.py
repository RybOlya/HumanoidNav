"""Thesis box plots from evaluation episodes and training logs.

Evaluation (one ``*_episodes.csv`` per policy, written by eval_nav.py):

    pixi run python scripts/splat/plot_results.py eval \
        --runs "RGB=logs/.../eval/policy_obstacles_episodes.csv" "Blind=logs/.../eval/policy_obstacles_episodes.csv" \
        --out research/warehouse/figures/eval_obstacles

Training (success rate per iteration, grouped into blocks of iterations):

    pixi run python scripts/splat/plot_results.py training \
        --logs research/warehouse/train_rgb_obstacles.log research/warehouse/train_rgb_obstacles_resume.log \
        --block 100 --out research/warehouse/figures/training_success_blocks
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "research"))
from plotting import figsize, save_figure, thesis_style  # noqa: E402

OUTCOMES = ["success", "collision", "fall", "timeout"]


def boxplot(ax, data: list[np.ndarray], labels: list[str], ylabel: str) -> None:
    """Box = quartiles, line = median, whiskers = 1.5 IQR, circles = outliers, white diamond = mean."""
    ax.boxplot(data, tick_labels=labels, widths=0.55, showmeans=True, patch_artist=True,
               boxprops=dict(facecolor="white", linewidth=0.8),
               medianprops=dict(color="C1", linewidth=1.2),
               meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black", markersize=3.5),
               flierprops=dict(marker="o", markersize=2.5, markerfacecolor="none", markeredgecolor="0.4"),
               whiskerprops=dict(linewidth=0.8), capprops=dict(linewidth=0.8))
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)


def read_episodes(path: str) -> dict[str, np.ndarray]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    cols = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    out = {k: v.astype(float) for k, v in cols.items() if k != "outcome"}
    out["outcome"] = cols["outcome"]
    return out


def cmd_eval(args) -> None:
    labels, runs = [], []
    for spec in args.runs:
        label, path = spec.split("=", 1)
        labels.append(label)
        runs.append(read_episodes(path))
    ok = [r["outcome"] == "success" for r in runs]

    fig, axes = plt.subplots(1, 3, figsize=figsize("thesis", 0.36))
    boxplot(axes[0], [r["spl"] for r in runs], labels, "SPL (all episodes)")
    axes[0].set_ylim(-0.03, 1.03)
    boxplot(axes[1], [r["path_m"][m] / r["start_geodesic_m"][m] for r, m in zip(runs, ok)], labels,
            "path / shortest route (successes)")
    axes[1].axhline(1.0, color="0.5", linewidth=0.6, linestyle="--")
    boxplot(axes[2], [r["time_s"][m] for r, m in zip(runs, ok)], labels, "time to goal (s, successes)")
    fig.tight_layout()
    save_figure(fig, args.out)

    # outcome shares per start distance, one stacked bar group per policy
    edges = np.array(args.edges, dtype=float)
    edges[-1] += 0.01
    fig, ax = plt.subplots(figsize=figsize("thesis", 0.4))
    n_bins, width = len(edges) - 1, 0.8 / len(runs)
    for j, r in enumerate(runs):
        b = np.clip(np.digitize(r["start_geodesic_m"], edges) - 1, 0, n_bins - 1)
        x = np.arange(n_bins) + (j - (len(runs) - 1) / 2) * width
        bottom = np.zeros(n_bins)
        for k, name in enumerate(OUTCOMES):
            share = np.array([np.mean(r["outcome"][b == i] == name) if np.any(b == i) else 0 for i in range(n_bins)])
            ax.bar(x, 100 * share, width * 0.92, bottom=bottom, color=f"C{k}", edgecolor="black", linewidth=0.4,
                   label=name if j == 0 else None)
            bottom += 100 * share
        for xi in x:
            ax.text(xi, 101, labels[j], ha="center", va="bottom", fontsize=6, rotation=90)
    ax.set_xticks(np.arange(n_bins), [f"{a:.1f}–{b:.1f}" for a, b in zip(edges[:-1], edges[1:])])
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_xlabel("shortest route at start (m)")
    ax.set_ylabel("episodes (%)")
    ax.set_ylim(0, 125)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    save_figure(fig, args.out + "_by_distance")


def parse_log(paths: list[str], key: str) -> dict[int, float]:
    rows: dict[int, float] = {}
    for p in paths:
        text = open(p, errors="ignore").read().replace("\r", "")
        blocks = re.split(r"Learning iteration (\d+)/\d+", text)
        for i in range(1, len(blocks) - 1, 2):
            m = re.search(re.escape(key) + r":\s*(-?[\d.]+)", blocks[i + 1])
            if m:
                rows[int(blocks[i])] = float(m.group(1))
    return rows


def cmd_training(args) -> None:
    rows = parse_log(args.logs, args.key)
    it = np.array(sorted(rows))
    v = 100 * np.array([rows[i] for i in it]) if args.percent else np.array([rows[i] for i in it])
    start = (it[0] // args.block) * args.block
    groups, labels = [], []
    for s in range(start, it[-1] + 1, args.block):
        m = (it >= s) & (it < s + args.block)
        if m.sum() >= 5:
            groups.append(v[m])
            labels.append(f"{s}")
    fig, ax = plt.subplots(figsize=figsize("single", 0.7))
    boxplot(ax, groups, labels, args.ylabel)
    ax.set_xlabel(f"PPO iteration (blocks of {args.block}, labelled by first iteration)")
    save_figure(fig, args.out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--runs", nargs="+", required=True, help='"label=path/to/*_episodes.csv"')
    e.add_argument("--out", required=True, help="output path without extension")
    e.add_argument("--edges", nargs="+", type=float, default=[1.5, 3.0, 4.5, 6.0, 8.0],
                   help="start-route bins [m] for the outcome plot")
    t = sub.add_parser("training")
    t.add_argument("--logs", nargs="+", required=True)
    t.add_argument("--key", default="Episode_Termination/goal_reached")
    t.add_argument("--ylabel", default="success per iteration (%)")
    t.add_argument("--percent", action=argparse.BooleanOptionalAction, default=True)
    t.add_argument("--block", type=int, default=100)
    t.add_argument("--out", required=True)
    args = p.parse_args()
    thesis_style()
    cmd_eval(args) if args.cmd == "eval" else cmd_training(args)


if __name__ == "__main__":
    main()
