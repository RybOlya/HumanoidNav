#!/usr/bin/env python3
"""score_warehouse.py - READ-ONLY for the research loop.

Training-time score of a g1_warehouse_nav run (last-50-iteration means):

  success_rate    share of envs whose last episode reached the goal
  collision_rate  ... ended by a non-foot contact
  fall_rate       ... ended by tilt or low base height
  timeout_rate    ... ran out of time
  progress_frac   mean fraction of the start geodesic distance covered
  action_std      last policy std
  iterations      logged iterations

Usage:
  python research/score_warehouse.py                     # latest run
  python research/score_warehouse.py --logdir logs/rsl_rl/g1_warehouse_nav/<run>
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np


def latest_run(logdir: str) -> str:
    runs = [
        os.path.join(logdir, d) for d in os.listdir(logdir)
        if os.path.isdir(os.path.join(logdir, d)) and any(f.startswith("events.") for f in os.listdir(os.path.join(logdir, d)))
    ]
    if not runs:
        sys.exit(f"[score] no runs in {logdir}")
    return max(runs, key=os.path.getmtime)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", default="logs/rsl_rl/g1_warehouse_nav")
    ap.add_argument("--window", type=int, default=50)
    args = ap.parse_args()

    run = args.logdir if any(f.startswith("events.") for f in os.listdir(args.logdir)) else latest_run(args.logdir)
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(run, size_guidance={"scalars": 0})
    ea.Reload()
    s = {t: np.array([e.value for e in ea.Scalars(t)]) for t in ea.Tags().get("scalars", [])}

    def last(tag):
        v = s.get(tag, np.array([]))
        return float(v[-args.window:].mean()) if len(v) else float("nan")

    fall = last("Episode_Termination/fall_tilt") + last("Episode_Termination/fall_height")
    std = s.get("Policy/mean_std", np.array([np.nan]))
    print(f"[score] run: {run}", file=sys.stderr)
    print(f"success_rate:   {last('Episode_Termination/goal_reached'):.4f}")
    print(f"collision_rate: {last('Episode_Termination/collision'):.4f}")
    print(f"fall_rate:      {fall:.4f}")
    print(f"timeout_rate:   {last('Episode_Termination/time_out'):.4f}")
    print(f"progress_frac:  {last('Metrics/goal/progress_frac'):.4f}")
    print(f"action_std:     {float(std[-1]):.4f}")
    print(f"mean_reward:    {last('Train/mean_reward'):.4f}")
    print(f"iterations:     {len(s.get('Train/mean_reward', []))}")


if __name__ == "__main__":
    main()
