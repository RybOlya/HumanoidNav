#!/usr/bin/env python3
"""score.py  –  READ-ONLY.  Do not edit.

Reads the latest g1_room_nav TensorBoard event file and prints:

  success_rate: 0.220000
  error_pos:    1.300000
  fall_rate:    0.400000
  action_std:   1.470000
  mean_reward:  -1.900000

success_rate, error_pos, fall_rate, mean_reward: mean of the LAST 50 logged
  iterations.
action_std: last logged value.

Usage (from project root):
  python research/score.py
  python research/score.py --logdir logs/rsl_rl/g1_room_nav/2026-09-23_09-32-25
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np


def latest_run(logdir: str) -> str:
    """Return the path of the most recently modified run directory."""
    runs = [
        os.path.join(logdir, d)
        for d in os.listdir(logdir)
        if os.path.isdir(os.path.join(logdir, d))
    ]
    if not runs:
        sys.exit(f"[score] no runs found in {logdir}")
    return max(runs, key=os.path.getmtime)


def load_scalars(run_dir: str) -> dict[str, list[float]]:
    """Load all scalar series from the event file in run_dir."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
    except ImportError:
        sys.exit("[score] tensorboard not installed: pip install tensorboard")

    ea = EventAccumulator(run_dir, size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    return {t: [e.value for e in ea.Scalars(t)] for t in tags}


def last50_mean(series: list[float]) -> float:
    arr = np.array(series)
    return float(arr[-50:].mean()) if len(arr) >= 1 else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score latest nav training run.")
    parser.add_argument(
        "--logdir",
        default="logs/rsl_rl/g1_room_nav",
        help="Root log directory or a specific run directory.",
    )
    args = parser.parse_args()

    # Accept either the root logdir or a specific run directory.
    if os.path.isfile(
        os.path.join(
            args.logdir,
            next(
                (f for f in os.listdir(args.logdir) if f.startswith("events.")),
                "",
            ),
        )
    ):
        run_dir = args.logdir
    else:
        run_dir = latest_run(args.logdir)

    print(f"[score] run: {run_dir}", file=sys.stderr)
    scalars = load_scalars(run_dir)

    def get(key: str) -> list[float]:
        return scalars.get(key, [])

    success_rate = last50_mean(get("Metrics/success_rate"))
    error_pos    = last50_mean(get("Metrics/pose_command/error_pos"))
    fall_rate    = last50_mean(get("Episode_Termination/base_contact"))
    mean_reward  = last50_mean(get("Train/mean_reward"))

    action_std_series = get("Policy/mean_std")
    action_std = float(action_std_series[-1]) if action_std_series else float("nan")

    print(f"success_rate: {success_rate:.6f}")
    print(f"error_pos:    {error_pos:.6f}")
    print(f"fall_rate:    {fall_rate:.6f}")
    print(f"action_std:   {action_std:.6f}")
    print(f"mean_reward:  {mean_reward:.6f}")


if __name__ == "__main__":
    main()
