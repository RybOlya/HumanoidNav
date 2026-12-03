"""Photometric domain randomisation applied to splat renders before encoding."""

from __future__ import annotations

import math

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


class LightingDR:
    """Per-episode relighting of the splat, whose colours carry the lighting of the scan day.

    Keys of ``dr`` (0 disables each part):

    - ``light_pools``: amplitude of a world-locked illumination field: ``light_pool_count`` Gaussian
      pools over the scene (sigma 1.5-6 m), brighter or darker; pixel gain ``exp(amp * field)``.
    - ``exposure_ev``: per-episode exposure offset, uniform +- EV (gain ``2**ev``), clipped at white.
    - ``gamma``: per-episode tone curve exponent in [1/(1+g), 1+g].
    - ``white_balance``: colour temperature shift, warm (red up, blue down) or cool.
    - ``dark_prob``: share of episodes with the warehouse lights mostly off (ambient 5-40%).
    - ``lamp``: robot-mounted lamp in dark episodes: cone of half-width ``lamp_fov_deg`` with
      inverse-square falloff, as bright as normal lighting at ``lamp_range`` m.
    - ``auto_exposure``: the camera rescales mean brightness towards 0.45 (strength 0.5-1 per
      episode); sensor noise ``lowlight_noise`` grows with that gain, as on a real sensor.
    """

    def __init__(self, n: int, dr: dict, scene_xy_lo: torch.Tensor, scene_xy_hi: torch.Tensor, device) -> None:
        self.dr, self.dev = dr, device
        self.lo, self.hi = scene_xy_lo.to(device), scene_xy_hi.to(device)
        L = int(dr.get("light_pool_count", 12))
        self.centres = torch.zeros(n, L, 2, device=device)
        self.sigma = torch.ones(n, L, device=device)
        self.amp = torch.zeros(n, L, device=device)
        self.ev = torch.zeros(n, device=device)
        self.gamma = torch.ones(n, device=device)
        self.wb = torch.ones(n, 1, 1, 3, device=device)
        self.ambient = torch.ones(n, device=device)
        self.lamp_power = torch.zeros(n, device=device)
        self.ae = torch.zeros(n, device=device)

    @property
    def enabled(self) -> bool:
        keys = ("light_pools", "exposure_ev", "gamma", "white_balance", "dark_prob", "auto_exposure")
        return any(self.dr.get(k, 0.0) > 0 for k in keys)

    def reset(self, env_ids) -> None:
        dr, dev = self.dr, self.dev
        n = self.ev[env_ids].shape[0]
        L = self.centres.shape[1]

        def u(a, b, *shape):
            return a + (b - a) * torch.rand(n, *shape, device=dev)

        self.centres[env_ids] = self.lo + (self.hi - self.lo) * torch.rand(n, L, 2, device=dev)
        self.sigma[env_ids] = u(1.5, 6.0, L)
        self.amp[env_ids] = dr.get("light_pools", 0.0) * u(-1.0, 1.0, L)
        self.ev[env_ids] = dr.get("exposure_ev", 0.0) * u(-1.0, 1.0)
        g = dr.get("gamma", 0.0)
        self.gamma[env_ids] = torch.exp(math.log(1.0 + g) * u(-1.0, 1.0))
        t = dr.get("white_balance", 0.0) * u(-1.0, 1.0)
        self.wb[env_ids] = torch.stack([1 + t, torch.ones_like(t), 1 - t], dim=-1).view(n, 1, 1, 3)
        dark = torch.rand(n, device=dev) < dr.get("dark_prob", 0.0)
        self.ambient[env_ids] = torch.where(dark, u(0.05, 0.4), torch.ones(n, device=dev))
        lamp = dark & (dr.get("lamp", 0.0) > 0)
        self.lamp_power[env_ids] = torch.where(lamp, u(0.7, 1.3), torch.zeros(n, device=dev))
        self.ae[env_ids] = dr.get("auto_exposure", 0.0) * u(0.5, 1.0)

    def __call__(self, rgb: torch.Tensor, depth: torch.Tensor, viewmats: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
        """``rgb`` (B, H, W, 3), ``depth`` (B, H, W) camera z-depth, ``viewmats`` (B, 4, 4) world->OpenCV."""
        dr = self.dr
        B, H, W, _ = rgb.shape
        d = depth.clamp(0.1, 40.0)
        gain = self.ambient.view(B, 1, 1).expand(B, H, W).clone()
        if dr.get("light_pools", 0.0) > 0:
            s = 4  # illumination is smooth: evaluate on a coarse grid, upsample
            ds = d[:, s // 2 :: s, s // 2 :: s]
            h, w = ds.shape[1:]
            v, u_ = torch.meshgrid(torch.arange(h, device=self.dev) * s + s / 2, torch.arange(w, device=self.dev) * s + s / 2,
                                   indexing="ij")
            x = (u_ - K[0, 2]) / K[0, 0]
            y = (v - K[1, 2]) / K[1, 1]
            pc = torch.stack([x.expand(B, h, w) * ds, y.expand(B, h, w) * ds, ds], dim=-1)
            R, t = viewmats[:, :3, :3], viewmats[:, :3, 3]
            pw = torch.einsum("bji,bhwj->bhwi", R, pc - t.view(B, 1, 1, 3))[..., :2]   # R^T (p - t)
            diff = pw.view(B, h * w, 1, 2) - self.centres.view(B, 1, -1, 2)
            field = (self.amp.view(B, 1, -1) * torch.exp(-(diff ** 2).sum(-1) / (2 * self.sigma.view(B, 1, -1) ** 2))).sum(-1)
            field = torch.nn.functional.interpolate(field.view(B, 1, h, w), size=(H, W), mode="bilinear", align_corners=False)
            gain = gain * torch.exp(field.view(B, H, W))
        if bool((self.lamp_power > 0).any()):
            v, u_ = torch.meshgrid(torch.linspace(-1, 1, H, device=self.dev), torch.linspace(-1, 1, W, device=self.dev),
                                   indexing="ij")
            hw = math.tan(math.radians(dr.get("lamp_fov_deg", 35.0)))
            fx = K[0, 0] / (W / 2)
            cone = torch.exp(-((u_ / fx) ** 2 + (v * H / W / fx) ** 2) / (2 * hw ** 2))
            r0 = dr.get("lamp_range", 2.0)
            gain = gain + self.lamp_power.view(B, 1, 1) * cone * ((r0 / d) ** 2).clamp(max=4.0)
        rgb = rgb * gain.unsqueeze(-1) * (2.0 ** self.ev).view(B, 1, 1, 1)
        if dr.get("auto_exposure", 0.0) > 0:
            lum = rgb.clamp(0, 1).mean(dim=(1, 2, 3))
            ae_gain = ((0.45 / lum.clamp_min(1e-3)) ** self.ae).clamp(0.25, 8.0)
            rgb = rgb * ae_gain.view(B, 1, 1, 1)
            sigma = dr.get("lowlight_noise", 0.0) * ae_gain.clamp_min(1.0).sqrt().view(B, 1, 1, 1)
            rgb = rgb + sigma * (rgb.clamp(0, 1) + 0.02).sqrt() * torch.randn_like(rgb)
        rgb = rgb.clamp(0.0, 1.0) ** self.gamma.view(B, 1, 1, 1)
        return (rgb * self.wb).clamp(0.0, 1.0)
