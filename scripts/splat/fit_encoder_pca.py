#!/usr/bin/env python3
"""Fit the PCA head of the frozen image encoder on renders of the scene.

Renders random robot-eye views from the navmap free space, runs the encoder,
and stores a whitened PCA of the pooled patch tokens and CLS token in
``<scene>/encoder_pca[_<encoder>].pt``. Also prints encoder throughput.

Usage:
    pixi run python scripts/splat/fit_encoder_pca.py --scene assets/scenes/linden_warehouse
    pixi run python scripts/splat/fit_encoder_pca.py --encoder dinov3_vits16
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

_SPLAT = os.path.join(
    os.path.dirname(__file__), "..", "..",
    "source/humanoidnav_tasks/humanoidnav_tasks/manager_based/navigation/splat",
)


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"splat_{name}", os.path.join(_SPLAT, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="assets/scenes/linden_warehouse")
    ap.add_argument("--views", type=int, default=4096)
    ap.add_argument("--patch_dim", type=int, default=32)
    ap.add_argument("--cls_dim", type=int, default=64)
    ap.add_argument("--grid", type=int, nargs=2, default=(3, 4))
    ap.add_argument("--encoder", default="dinov2_vits14", help="dinov2_vits14 | dinov3_vits16 | dinov3_vitb16")
    args = ap.parse_args()

    R, E = _load("renderer"), _load("encoder")
    nav = np.load(os.path.join(args.scene, "navmap.npz"))
    free = np.argwhere(nav["free"])
    rng = np.random.default_rng(0)
    cells = free[rng.choice(len(free), args.views)]
    xy = nav["origin"] + (cells + rng.random((args.views, 2))) * nav["resolution"]

    dev = "cuda"
    rend = R.GaussianSplatRenderer(os.path.join(args.scene, "gaussians.pt"), R.CameraSpec(), device=dev)
    enc = E.FrozenDinoEncoder(model_name=args.encoder, grid=tuple(args.grid), device=dev)

    pooled_all, cls_all = [], []
    B = 64
    t_render = t_enc = 0.0
    for s in range(0, args.views, B):
        n = min(B, args.views - s)
        pos = torch.tensor(np.c_[xy[s : s + n], rng.uniform(1.1, 1.3, n)], dtype=torch.float32, device=dev)
        yaw = torch.rand(n, device=dev) * 2 * math.pi
        pitch = torch.deg2rad(torch.empty(n, device=dev).uniform_(5, 25))
        cy, sy, cp, sp = torch.cos(yaw / 2), torch.sin(yaw / 2), torch.cos(pitch / 2), torch.sin(pitch / 2)
        quat = torch.stack([cy * cp, -sy * sp, cy * sp, sy * cp], dim=-1)
        torch.cuda.synchronize(); t0 = time.time()
        rgb, _ = rend.render(pos, R.quat_to_rotmat_wxyz(quat))
        torch.cuda.synchronize(); t1 = time.time()
        pooled, cls = enc.tokens(rgb)
        torch.cuda.synchronize(); t2 = time.time()
        if s > 0:
            t_render += t1 - t0
            t_enc += t2 - t1
        pooled_all.append(pooled)
        cls_all.append(cls)
    nb = args.views // B - 1
    print(f"per batch of {B}: render {t_render / nb * 1000:.1f} ms, encode {t_enc / nb * 1000:.1f} ms")

    pca = E.fit_pca(torch.cat(pooled_all), torch.cat(cls_all), args.patch_dim, args.cls_dim)
    out = E.pca_file(args.scene, args.encoder)
    torch.save({k: v.cpu() for k, v in pca.items()}, out)
    enc.load_pca(out)
    print(f"feature dim {enc.feature_dim} -> {out}")


if __name__ == "__main__":
    main()
