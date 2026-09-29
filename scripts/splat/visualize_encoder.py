#!/usr/bin/env python3
"""Thesis figures: what the frozen encoder does to a robot camera frame.

For a few robot-eye views of the splat, shows every stage between the
rendered image and the vector the navigation policy receives:

    (a) splat render            what the gaussian splat produces at the robot's head
    (b) domain randomisation    the same frame after the training-time photometric DR
    (c) ViT input               resized to a multiple of the patch size, patch grid overlaid
    (d) patch features          first 3 principal components of the patch tokens as RGB
    (e) floor similarity        cosine similarity of each patch to the floor right in front
    (f) pooled grid             the 3x4 average-pooled cells the policy keeps (PCA colours)
    (g) policy input            the final whitened-PCA vector (12 cells x 32 + 64 CLS)

With several encoders (e.g. ``--encoders dinov2_vits14 dinov3_vits16``) it also
writes a side-by-side comparison and a DR-invariance table (cosine similarity of
the policy vector between a clean frame and its augmented copies, vs. between
different places).

Usage:
    pixi run python scripts/splat/visualize_encoder.py --encoders dinov2_vits14 dinov3_vits16
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

_SPLAT = os.path.join(
    os.path.dirname(__file__), "..", "..",
    "source/humanoidnav_tasks/humanoidnav_tasks/manager_based/navigation/splat",
)
_KNOBS = os.path.join(os.path.dirname(__file__), "..", "..", "research", "warehouse_knobs.py")


def _load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


R = _load(os.path.join(_SPLAT, "renderer.py"), "splat_renderer")
E = _load(os.path.join(_SPLAT, "encoder.py"), "splat_encoder")
A = _load(os.path.join(_SPLAT, "augment.py"), "splat_augment")
K = _load(_KNOBS, "warehouse_knobs")

DR = {
    "brightness": K.DR_BRIGHTNESS, "contrast": K.DR_CONTRAST, "saturation": K.DR_SATURATION,
    "noise_std": K.DR_NOISE_STD,
}
PRETTY = {"dinov2_vits14": "DINOv2 ViT-S/14", "dinov3_vits16": "DINOv3 ViT-S/16", "dinov3_vitb16": "DINOv3 ViT-B/16"}


def pick_views(scene: str, n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Head-height camera poses in open floor, looking along an aisle axis."""
    nf = np.load(os.path.join(scene, "navfields.npz"))
    clear = nf["clearance"]
    cells = np.argwhere(clear > np.quantile(clear[clear > 0], 0.6))
    rng = np.random.default_rng(seed)
    cells = cells[rng.choice(len(cells), n, replace=False)]
    xy = nf["origin"] + (cells + 0.5) * float(nf["res"])
    yaw = rng.choice([0.0, 0.5, 1.0, 1.5], n) * math.pi
    pos = torch.tensor(np.c_[xy, np.full(n, 1.2)], dtype=torch.float32)
    pitch = math.radians(K.CAMERA_PITCH_DEG)
    y = torch.tensor(yaw, dtype=torch.float32)
    cy, sy, cp, sp = torch.cos(y / 2), torch.sin(y / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    quat = torch.stack([cy * cp, -sy * sp, cy * sp, sy * cp], dim=-1)
    return pos, R.quat_to_rotmat_wxyz(quat)


def pca_rgb(feats: torch.Tensor, basis=None):
    """(N, D) -> (N, 3) in [0, 1] from the first 3 principal components."""
    mean = feats.mean(0) if basis is None else basis[0]
    if basis is None:
        _, _, V = torch.pca_lowrank(feats - mean, q=3, center=False)
        proj = (feats - mean) @ V
        lo, hi = torch.quantile(proj, 0.01, dim=0), torch.quantile(proj, 0.99, dim=0)
        basis = (mean, V, lo, hi)
    _, V, lo, hi = basis
    proj = (feats - mean) @ V
    return ((proj - lo) / (hi - lo)).clamp(0, 1), basis


def analyse(enc, rgb_clean: torch.Tensor, rgb_dr: torch.Tensor) -> dict:
    """Everything the figure needs for one encoder, on the augmented frames."""
    x = enc.preprocess(rgb_dr)
    patches, cls = enc.patch_map(rgb_dr)  # (B, D, h, w)
    B, D, h, w = patches.shape
    flat = patches.permute(0, 2, 3, 1).reshape(-1, D)
    col, basis = pca_rgb(flat)
    pca_img = col.reshape(B, h, w, 3)

    unit = F.normalize(patches, dim=1)
    floor = unit[:, :, -2:, w // 2 - 1 : w // 2 + 1].mean(dim=(2, 3))  # patches just in front of the feet
    sim = torch.einsum("bdhw,bd->bhw", unit, F.normalize(floor, dim=1))

    pooled = F.adaptive_avg_pool2d(patches, enc.grid)  # (B, D, gh, gw)
    gh, gw = enc.grid
    pooled_col, _ = pca_rgb(pooled.permute(0, 2, 3, 1).reshape(-1, D), basis)
    pooled_img = pooled_col.reshape(B, gh, gw, 3)
    vec = enc(rgb_dr)
    return dict(
        vit_in=x.float() * enc.std + enc.mean, h=h, w=w, patch=enc.patch, pca=pca_img, sim=sim,
        pooled=pooled_img, vec=vec, vec_clean=enc(rgb_clean),
    )


def _np(t):
    return t.detach().float().cpu().numpy()


def vec_image(v: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """(F,) policy vector -> 2D heatmap: one row per pooled cell, CLS wrapped below."""
    cells = grid[0] * grid[1]
    k = (len(v) - 64) // cells
    rows = v[: cells * k].reshape(cells, k)
    cls = v[cells * k :].reshape(-1, k) if (len(v) - cells * k) % k == 0 else None
    return np.concatenate([rows, np.full((1, k), np.nan), cls], axis=0) if cls is not None else rows


def pipeline_figure(name: str, rgb: torch.Tensor, rgb_dr: torch.Tensor, res: dict, grid, out: str) -> None:
    B = rgb.shape[0]
    cols = ["(a) splat render", "(b) + domain randomisation", f"(c) ViT input, {res['h']}x{res['w']} patches",
            "(d) patch features (PCA→RGB)", "(e) similarity to floor ahead", f"(f) pooled {grid[0]}x{grid[1]} grid",
            f"(g) policy input ({res['vec'].shape[1]}-d)"]
    fig, axes = plt.subplots(B, len(cols), figsize=(3.1 * len(cols), 1.95 * B), squeeze=False,
                             gridspec_kw=dict(wspace=0.04, hspace=0.08))
    for b in range(B):
        vit = _np(res["vit_in"][b].permute(1, 2, 0)).clip(0, 1)
        panels = [_np(rgb[b]), _np(rgb_dr[b]), vit, _np(res["pca"][b]), _np(res["sim"][b]), _np(res["pooled"][b])]
        for c, img in enumerate(panels):
            ax = axes[b, c]
            if c == 4:
                ax.imshow(img, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
            else:
                ax.imshow(img, interpolation="nearest")
            if c == 2:
                p = res["patch"]
                for i in range(1, res["h"]):
                    ax.axhline(i * p - 0.5, color="w", lw=0.3, alpha=0.6)
                for j in range(1, res["w"]):
                    ax.axvline(j * p - 0.5, color="w", lw=0.3, alpha=0.6)
            if c == 5:
                for i in range(1, grid[0]):
                    ax.axhline(i - 0.5, color="k", lw=1)
                for j in range(1, grid[1]):
                    ax.axvline(j - 0.5, color="k", lw=1)
        ax = axes[b, 6]
        ax.imshow(vec_image(_np(res["vec"][b]), grid), cmap="coolwarm", vmin=-3, vmax=3, aspect="auto",
                  interpolation="nearest")
        for ax in axes[b]:
            ax.set_xticks([]); ax.set_yticks([])
    for c, t in enumerate(cols):
        axes[0, c].set_title(t, fontsize=9)
    fig.suptitle(f"{PRETTY.get(name, name)}: from splat pixels to the navigation policy's observation", fontsize=11)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}/encoder_pipeline_{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def comparison_figure(names, rgb_dr, results, out: str) -> None:
    B = rgb_dr.shape[0]
    cols = ["input"] + [f"{PRETTY.get(n, n)}\n{t}" for n in names for t in ("patch features", "floor similarity")]
    fig, axes = plt.subplots(B, len(cols), figsize=(3.1 * len(cols), 1.95 * B), squeeze=False,
                             gridspec_kw=dict(wspace=0.04, hspace=0.08))
    for b in range(B):
        axes[b, 0].imshow(_np(rgb_dr[b]))
        for k, n in enumerate(names):
            axes[b, 1 + 2 * k].imshow(_np(results[n]["pca"][b]), interpolation="nearest")
            axes[b, 2 + 2 * k].imshow(_np(results[n]["sim"][b]), cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        for ax in axes[b]:
            ax.set_xticks([]); ax.set_yticks([])
    for c, t in enumerate(cols):
        axes[0, c].set_title(t, fontsize=9)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}/encoder_comparison.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def invariance(enc, renderer, pos, rot, n_aug: int) -> dict:
    """Cosine similarity of the policy vector: clean vs augmented (same place) and across places."""
    rgb, _ = renderer.render(pos, rot)
    clean = F.normalize(enc(rgb), dim=1)
    same = []
    for _ in range(n_aug):
        gain = A.random_gain(rgb.shape[0], K.DR_CHANNEL_GAIN, rgb.device)
        same.append((F.normalize(enc(A.photometric(rgb, gain, DR)), dim=1) * clean).sum(1))
    same = torch.stack(same).mean().item()
    cross = clean @ clean.T
    off = cross[~torch.eye(len(clean), dtype=torch.bool, device=cross.device)].mean().item()
    return {"cos_clean_vs_dr": same, "cos_between_places": off, "margin": same - off}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default="assets/scenes/linden_warehouse")
    ap.add_argument("--encoders", nargs="+", default=["dinov2_vits14"])
    ap.add_argument("--views", type=int, default=4)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", default="research/warehouse/figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda"
    torch.manual_seed(args.seed)

    cam = R.CameraSpec(width=K.IMAGE_WIDTH, height=K.IMAGE_HEIGHT, hfov_deg=K.CAMERA_HFOV_DEG)
    renderer = R.GaussianSplatRenderer(os.path.join(args.scene, "gaussians.pt"), cam, device=dev,
                                       max_gaussians=K.MAX_GAUSSIANS)
    pos, rot = pick_views(args.scene, args.views, args.seed)
    rgb, _ = renderer.render(pos.to(dev), rot.to(dev))
    rgb_dr = A.photometric(rgb, A.random_gain(rgb.shape[0], K.DR_CHANNEL_GAIN, dev), DR)

    pos_many, rot_many = pick_views(args.scene, 64, args.seed + 1)
    results, stats = {}, {}
    for name in args.encoders:
        pca = E.pca_file(args.scene, name)
        enc = E.FrozenDinoEncoder(model_name=name, pca_path=pca if os.path.exists(pca) else None, device=dev)
        if enc.pca is None:
            print(f"[warn] no PCA head for {name} ({pca}); run fit_encoder_pca.py --encoder {name}")
        results[name] = analyse(enc, rgb, rgb_dr)
        pipeline_figure(name, rgb, rgb_dr, results[name], enc.grid, args.out)
        stats[name] = invariance(enc, renderer, pos_many.to(dev), rot_many.to(dev), n_aug=8)
        stats[name].update(feature_dim=enc.feature_dim, patches=[results[name]["h"], results[name]["w"]],
                           params_M=sum(p.numel() for p in enc.model.parameters()) / 1e6)
        print(name, json.dumps(stats[name]))
        del enc
        torch.cuda.empty_cache()
    if len(args.encoders) > 1:
        comparison_figure(args.encoders, rgb_dr, results, args.out)
    with open(os.path.join(args.out, "encoder_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print("figures ->", args.out)


if __name__ == "__main__":
    main()
