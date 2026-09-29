#!/usr/bin/env python3
"""Render robot-eye views from the prepared splat to check alignment and speed.

Picks free cells from the navmap, puts a camera at head height looking in
four directions, and writes a contact sheet. Also times a batched render at
the training batch size.

Usage:
    pixi run python scripts/splat/preview_render.py --scene assets/scenes/linden_warehouse
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import sys
import time

import numpy as np
import torch

_RENDERER = os.path.join(
    os.path.dirname(__file__), "..", "..",
    "source/humanoidnav_tasks/humanoidnav_tasks/manager_based/navigation/splat/renderer.py",
)
_spec = importlib.util.spec_from_file_location("splat_renderer", _RENDERER)
R = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = R
_spec.loader.exec_module(R)


def yaw_pitch_quat(yaw: torch.Tensor, pitch: float) -> torch.Tensor:
    """wxyz quaternion for yaw about z then pitch about the new y (positive = look down)."""
    cy, sy = torch.cos(yaw / 2), torch.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    return torch.stack([cy * cp, -sy * sp, cy * sp, sy * cp], dim=-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="assets/scenes/linden_warehouse")
    ap.add_argument("--num", type=int, default=4, help="number of free-space spots")
    ap.add_argument("--height", type=float, default=1.2)
    ap.add_argument("--pitch_deg", type=float, default=15.0)
    ap.add_argument("--sh_degree", type=int, default=0)
    ap.add_argument("--width", type=int, default=224)
    ap.add_argument("--height_px", type=int, default=126)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--radius_clip", type=float, default=0.0)
    ap.add_argument("--max_gaussians", type=int, default=2_000_000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import imageio.v2 as imageio

    nav = np.load(os.path.join(args.scene, "navmap.npz"))
    free = np.argwhere(nav["free"] & (nav["clearance"] > 0.8))
    rng = np.random.default_rng(3)
    cells = free[rng.choice(len(free), args.num, replace=False)]
    xy = nav["origin"] + (cells + 0.5) * nav["resolution"]

    cam = R.CameraSpec(width=args.width, height=args.height_px)
    t0 = time.time()
    rend = R.GaussianSplatRenderer(
        os.path.join(args.scene, "gaussians.pt"), cam, sh_degree=args.sh_degree, radius_clip=args.radius_clip,
        max_gaussians=args.max_gaussians,
    )
    print(f"loaded {rend.num_gaussians} gaussians in {time.time() - t0:.1f}s, "
          f"GPU mem {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    yaws = torch.tensor([0.0, math.pi / 2, math.pi, -math.pi / 2], device="cuda")
    pos = torch.tensor(
        [[x, y, args.height] for x, y in xy for _ in yaws], device="cuda", dtype=torch.float32
    )
    quat = yaw_pitch_quat(yaws.repeat(len(xy)), math.radians(args.pitch_deg))
    rgb, depth = rend.render(pos, R.quat_to_rotmat_wxyz(quat), with_depth=True)
    rows = []
    for i in range(len(xy)):
        rows.append(np.concatenate([(rgb[i * 4 + k].cpu().numpy() * 255).astype(np.uint8) for k in range(4)], axis=1))
    sheet = np.concatenate(rows, axis=0)
    out = args.out or os.path.join(args.scene, f"preview_sh{args.sh_degree}.png")
    imageio.imwrite(out, sheet)
    print("spots (x, y):", np.round(xy, 2).tolist(), "->", out)
    print("depth range", float(depth.min()), float(depth.max()))

    # Timing at training batch size.
    idx = torch.randint(0, len(pos), (args.batch,), device="cuda")
    p, q = pos[idx], R.quat_to_rotmat_wxyz(quat[idx])
    rend.render(p, q)
    torch.cuda.synchronize()
    t0 = time.time()
    n = 5
    for _ in range(n):
        rend.render(p, q)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / n
    print(f"batch {args.batch} @ {cam.width}x{cam.height}: {dt * 1000:.1f} ms/render, "
          f"peak mem {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
