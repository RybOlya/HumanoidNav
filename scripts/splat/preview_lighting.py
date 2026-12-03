#!/usr/bin/env python3
"""Contact sheet of the lighting randomization (splat.augment.LightingDR) on robot-eye views.

Rows: original render, then one lighting condition each; columns: free-space spots.

Usage:
    pixi run python scripts/splat/preview_lighting.py --out research/warehouse/lighting_preview.png
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import sys

import numpy as np
import torch

_SPLAT = os.path.join(os.path.dirname(__file__), "..", "..",
                      "source/humanoidnav_tasks/humanoidnav_tasks/manager_based/navigation/splat")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"splat_{name}", os.path.join(_SPLAT, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


R, A = _load("renderer"), _load("augment")

CONDITIONS = {
    "light pools": dict(light_pools=0.8),
    "exposure -1 EV": dict(exposure_ev=1.0, _ev=-1.0),
    "exposure +1 EV": dict(exposure_ev=1.0, _ev=1.0),
    "warm + gamma": dict(white_balance=0.15, gamma=0.3, _wb=1.0, _gamma=1.0),
    "dark, auto-exposure": dict(dark_prob=1.0, auto_exposure=1.0, lowlight_noise=0.04),
    "dark, lamp + auto-exposure": dict(dark_prob=1.0, lamp=1.0, auto_exposure=1.0, lowlight_noise=0.04),
    "all (training mix)": dict(light_pools=0.6, exposure_ev=0.7, gamma=0.25, white_balance=0.1, dark_prob=0.3,
                               lamp=1.0, auto_exposure=1.0, lowlight_noise=0.03),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="assets/scenes/linden_warehouse")
    ap.add_argument("--num", type=int, default=5)
    ap.add_argument("--height", type=float, default=1.25)
    ap.add_argument("--pitch_deg", type=float, default=15.0)
    ap.add_argument("--width", type=int, default=224)
    ap.add_argument("--height_px", type=int, default=126)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", default="research/warehouse/lighting_preview.png")
    args = ap.parse_args()

    import cv2
    import imageio.v2 as imageio

    torch.manual_seed(args.seed)
    nav = np.load(os.path.join(args.scene, "navmap.npz"))
    free = np.argwhere(nav["free"] & (nav["clearance"] > 0.8))
    rng = np.random.default_rng(args.seed)
    xy = nav["origin"] + (free[rng.choice(len(free), args.num, replace=False)] + 0.5) * nav["resolution"]
    yaw = torch.tensor(rng.uniform(-math.pi, math.pi, args.num), device="cuda", dtype=torch.float32)

    cam = R.CameraSpec(width=args.width, height=args.height_px)
    rend = R.GaussianSplatRenderer(os.path.join(args.scene, "gaussians.pt"), cam, device="cuda")
    pos = torch.tensor([[x, y, args.height] for x, y in xy], device="cuda", dtype=torch.float32)
    p = math.radians(args.pitch_deg)
    cy, sy, cp, sp = torch.cos(yaw / 2), torch.sin(yaw / 2), math.cos(p / 2), math.sin(p / 2)
    rot = R.quat_to_rotmat_wxyz(torch.stack([cy * cp, -sy * sp, cy * sp, sy * cp], dim=-1))
    rgb, depth = rend.render(pos, rot, with_depth=True)
    V, K = rend.viewmats(pos, rot), rend.K.view(-1, 3, 3)[0]
    sub = rend.means[:: max(1, rend.num_gaussians // 200000), :2].float()
    lo, hi = torch.quantile(sub, 0.02, dim=0), torch.quantile(sub, 0.98, dim=0)

    def label(img: np.ndarray, text: str) -> np.ndarray:
        img = img.copy()
        cv2.putText(img, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    def row(images: torch.Tensor, text: str) -> np.ndarray:
        tiles = [(im.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8) for im in images]
        return np.concatenate([label(tiles[0], text)] + tiles[1:], axis=1)

    rows = [row(rgb, "original (scan day)")]
    for name, cfg in CONDITIONS.items():
        dr = {k: v for k, v in cfg.items() if not k.startswith("_")}
        L = A.LightingDR(args.num, dr, lo, hi, "cuda")
        L.reset(slice(None))
        if "_ev" in cfg:
            L.ev[:] = cfg["_ev"]
        if "_wb" in cfg:
            L.wb[:] = torch.tensor([1 + dr["white_balance"], 1.0, 1 - dr["white_balance"]], device="cuda")
        if "_gamma" in cfg:
            L.gamma[:] = 1 + dr["gamma"]
        rows.append(row(L(rgb, depth, V, K), name))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    imageio.imwrite(args.out, np.concatenate(rows, axis=0))
    print("->", args.out)


if __name__ == "__main__":
    main()
