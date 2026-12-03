"""Frozen, offline-pretrained image encoder for RGB navigation.

The navigator never trains its vision backbone. A self-supervised ViT
(DINOv2 or DINOv3) turns each camera frame into patch tokens; the tokens are
average pooled onto a coarse grid (keeps left/right/near/far layout for
obstacle avoidance) and projected with a PCA fitted once on renders of the
scene. The policy sees ``grid_h * grid_w * pca_dim + cls_dim`` numbers per frame.

Supported ``model_name`` values:
    dinov2_vits14   torch.hub facebookresearch/dinov2 (ungated)
    dinov3_vits16   HF facebook/dinov3-vits16-pretrain-lvd1689m (gated, needs HF access)
    dinov3_vitb16   HF facebook/dinov3-vitb16-pretrain-lvd1689m (gated, needs HF access)
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

_HF_IDS = {
    "dinov3_vits16": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "dinov3_vitb16": "facebook/dinov3-vitb16-pretrain-lvd1689m",
}


def pca_file(scene_dir: str, model_name: str) -> str:
    """PCA head fitted for ``model_name`` on renders of ``scene_dir``."""
    name = "encoder_pca.pt" if model_name == "dinov2_vits14" else f"encoder_pca_{model_name}.pt"
    return os.path.join(scene_dir, name)


class FrozenDinoEncoder:
    def __init__(
        self,
        model_name: str = "dinov2_vits14",
        grid: tuple[int, int] = (3, 4),
        pca_path: str | None = None,
        device: str | torch.device = "cuda",
    ):
        self.device = torch.device(device)
        self.model_name = model_name
        if model_name in _HF_IDS:
            from transformers import AutoModel

            self.model = AutoModel.from_pretrained(_HF_IDS[model_name])
            self.patch = self.model.config.patch_size
            self.embed_dim = self.model.config.hidden_size
            self.num_prefix = 1 + self.model.config.num_register_tokens
            self._hf = True
        else:
            self.model = torch.hub.load("facebookresearch/dinov2", model_name, verbose=False)
            self.patch = self.model.patch_size
            self.embed_dim = self.model.embed_dim
            self._hf = False
        self.model = self.model.to(self.device).eval().half()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.grid = grid
        self.mean = torch.tensor(_IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(_IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        self.pca = None
        if pca_path is not None:
            self.load_pca(pca_path)

    # ------------------------------------------------------------------
    def preprocess(self, rgb: torch.Tensor) -> torch.Tensor:
        """``rgb`` (B, H, W, 3) in [0, 1] -> normalised (B, 3, H', W') with H', W' multiples of the patch size."""
        x = rgb.permute(0, 3, 1, 2)
        H, W = x.shape[-2:]
        h = max(1, round(H / self.patch)) * self.patch
        w = max(1, round(W / self.patch)) * self.patch
        if (h, w) != (H, W):
            x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
        return ((x - self.mean) / self.std).half()

    @torch.no_grad()
    def patch_map(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``rgb`` (B, H, W, 3) in [0, 1] -> patch features (B, D, h, w), cls (B, D)."""
        x = self.preprocess(rgb)
        h, w = x.shape[-2] // self.patch, x.shape[-1] // self.patch
        if self._hf:
            seq = self.model(pixel_values=x).last_hidden_state.float()
            cls, patches = seq[:, 0], seq[:, self.num_prefix :]
        else:
            out = self.model.forward_features(x)
            cls, patches = out["x_norm_clstoken"].float(), out["x_norm_patchtokens"].float()
        return patches.transpose(1, 2).reshape(-1, self.embed_dim, h, w), cls

    @torch.no_grad()
    def tokens(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``rgb`` (B, H, W, 3) in [0, 1] -> pooled patch grid (B, gh*gw, D), cls (B, D)."""
        patches, cls = self.patch_map(rgb)
        pooled = F.adaptive_avg_pool2d(patches, self.grid).flatten(2).transpose(1, 2)
        return pooled, cls

    # ------------------------------------------------------------------
    def load_pca(self, path: str) -> None:
        d = torch.load(path, map_location=self.device, weights_only=True)
        self.pca = {k: v.to(self.device) for k, v in d.items()}

    @property
    def feature_dim(self) -> int:
        gh, gw = self.grid
        if self.pca is None:
            return (gh * gw + 1) * self.embed_dim
        return gh * gw * self.pca["patch_basis"].shape[1] + self.pca["cls_basis"].shape[1]

    def project(self, pooled: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
        """Pooled grid + cls -> the vector the policy sees."""
        if self.pca is None:
            return torch.cat([pooled.flatten(1), cls], dim=1)
        p = (pooled - self.pca["patch_mean"]) @ self.pca["patch_basis"] / self.pca["patch_scale"]
        c = (cls - self.pca["cls_mean"]) @ self.pca["cls_basis"] / self.pca["cls_scale"]
        return torch.cat([p.flatten(1), c], dim=1)

    def project_patches(self, patches: torch.Tensor, k: int) -> torch.Tensor:
        """Full-resolution patch map (B, D, h, w) -> the first ``k`` patch PCA components (B, k, h, w)."""
        x = patches.permute(0, 2, 3, 1)
        p = (x - self.pca["patch_mean"]) @ self.pca["patch_basis"][:, :k] / self.pca["patch_scale"][:k]
        return p.clamp(-5.0, 5.0).permute(0, 3, 1, 2)

    @torch.no_grad()
    def features_and_patches(self, rgb: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The policy vector and the (B, k, h, w) patch map from one backbone pass."""
        patches, cls = self.patch_map(rgb)
        pooled = F.adaptive_avg_pool2d(patches, self.grid).flatten(2).transpose(1, 2)
        return self.project(pooled, cls), self.project_patches(patches, k)

    @torch.no_grad()
    def __call__(self, rgb: torch.Tensor) -> torch.Tensor:
        return self.project(*self.tokens(rgb))


def fit_pca(pooled: torch.Tensor, cls: torch.Tensor, patch_dim: int, cls_dim: int) -> dict[str, torch.Tensor]:
    """Whitened PCA of pooled patch tokens (shared across grid cells) and of CLS tokens."""

    def _fit(x: torch.Tensor, k: int):
        mean = x.mean(0)
        U, S, V = torch.pca_lowrank(x - mean, q=k, center=False)
        proj = (x - mean) @ V[:, :k]
        return mean, V[:, :k], proj.std(0).clamp_min(1e-6)

    pm, pb, ps = _fit(pooled.reshape(-1, pooled.shape[-1]), patch_dim)
    cm, cb, cs = _fit(cls, cls_dim)
    return dict(patch_mean=pm, patch_basis=pb, patch_scale=ps, cls_mean=cm, cls_basis=cb, cls_scale=cs)
