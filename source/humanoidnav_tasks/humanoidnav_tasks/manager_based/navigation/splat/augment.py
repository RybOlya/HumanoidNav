"""Photometric domain randomisation applied to splat renders before encoding."""

from __future__ import annotations

import torch


def photometric(rgb: torch.Tensor, gain: torch.Tensor, dr: dict) -> torch.Tensor:
    """``rgb`` (B, H, W, 3) in [0, 1]; ``gain`` (B, 1, 1, 3) per-episode channel gain.

    Per call: brightness, contrast, saturation (uniform +- ``dr[...]``) and
    additive gaussian pixel noise (``dr["noise_std"]``).
    """
    n, dev = rgb.shape[0], rgb.device

    def u(scale):
        return 1.0 + scale * (2 * torch.rand(n, 1, 1, 1, device=dev) - 1)

    rgb = rgb * gain * u(dr.get("brightness", 0.0))
    mean = rgb.mean(dim=(1, 2, 3), keepdim=True)
    rgb = (rgb - mean) * u(dr.get("contrast", 0.0)) + mean
    gray = rgb.mean(dim=-1, keepdim=True)
    rgb = (rgb - gray) * u(dr.get("saturation", 0.0)) + gray
    if dr.get("noise_std", 0.0) > 0:
        rgb = rgb + dr["noise_std"] * torch.randn_like(rgb)
    return rgb.clamp(0.0, 1.0)


def random_gain(n: int, scale: float, device) -> torch.Tensor:
    return 1.0 + scale * (2 * torch.rand(n, 1, 1, 3, device=device) - 1)
