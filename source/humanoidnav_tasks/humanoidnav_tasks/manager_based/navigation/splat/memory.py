"""Ego-centric bird's-eye-view feature memory from a single RGB camera.

Every nav step:
  1. warp: the previous grid is moved into the current base frame with the
     odometry estimate of the motion since the last step (noisy in training,
     leg odometry on the robot), so remembered cells stay where they were in
     the world;
  2. write: every grid cell the camera sees on the floor plane (inverse
     perspective mapping, no depth) takes the DINO patch feature it projects
     to. Newest evidence overwrites, so things that moved away are forgotten
     only when the camera looks at that place again;
  3. unseen cells keep their feature; their confidence decays.

The grid is gravity-aligned and yaw-aligned with the base: rows run along
+x (forward) starting ``back`` metres behind the robot, columns along +y.
Channels: ``feat_dim`` patch features, confidence (1 = seen now, decays),
and a seen-this-step mask.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class EgoFeatureMemory:
    def __init__(
        self,
        num_envs: int,
        feat_dim: int,
        device: torch.device | str,
        size: int = 32,
        res: float = 0.125,
        back: float = 1.0,
        decay: float = 0.99,
        max_range: float = 4.5,
        odom_scale_std: float = 0.02,
        odom_yaw_std: float = 0.005,
        odom_scale_bias: float = 0.0,
        odom_yaw_bias: float = 0.0,
        debug_rgb: bool = False,
    ):
        self.n, self.C, self.S, self.res, self.back = num_envs, feat_dim, size, res, back
        self.decay, self.max_range = decay, max_range
        self.odom_scale_std, self.odom_yaw_std = odom_scale_std, odom_yaw_std
        self.odom_scale_bias, self.odom_yaw_bias = odom_scale_bias, odom_yaw_bias
        self.device = torch.device(device)
        # per-episode odometry drift: distance scale error and yaw bias [rad per nav step]
        self.scale_bias = torch.zeros(num_envs, 1, device=self.device)
        self.yaw_bias = torch.zeros(num_envs, device=self.device)
        self.feat = torch.zeros(num_envs, feat_dim, size, size, device=self.device)
        self.conf = torch.zeros(num_envs, 1, size, size, device=self.device)
        self.seen = torch.zeros(num_envs, 1, size, size, device=self.device)
        # camera colours stored and warped exactly like the features; for videos only, never observed
        self.rgb = torch.zeros(num_envs, 3, size, size, device=self.device) if debug_rgb else None
        self.last_xy = torch.zeros(num_envs, 2, device=self.device)
        self.last_yaw = torch.zeros(num_envs, device=self.device)
        self.fresh = torch.ones(num_envs, dtype=torch.bool, device=self.device)
        # cell centres in the base frame, (S*S, 2), row-major (row = x, col = y)
        x = -back + (torch.arange(size, device=self.device) + 0.5) * res
        y = -0.5 * size * res + (torch.arange(size, device=self.device) + 0.5) * res
        xx, yy = torch.meshgrid(x, y, indexing="ij")
        self.cells = torch.stack([xx, yy], dim=-1).view(-1, 2)

    @property
    def channels(self) -> int:
        return self.C + 2

    def reset(self, env_ids) -> None:
        self.feat[env_ids] = 0.0
        self.conf[env_ids] = 0.0
        self.seen[env_ids] = 0.0
        if self.rgb is not None:
            self.rgb[env_ids] = 0.0
        self.fresh[env_ids] = True
        n = self.yaw_bias[env_ids].shape[0]
        self.scale_bias[env_ids] = self.odom_scale_bias * torch.randn(n, 1, device=self.device)
        self.yaw_bias[env_ids] = self.odom_yaw_bias * torch.randn(n, device=self.device)

    def obs(self) -> torch.Tensor:
        return torch.cat([self.feat, self.conf, self.seen], dim=1)

    # ------------------------------------------------------------------
    def _to_norm(self, p: torch.Tensor) -> torch.Tensor:
        """Base-frame xy (..., 2) -> grid_sample coordinates (col = y, row = x) in [-1, 1]."""
        span = self.S * self.res
        gx = (p[..., 1] + 0.5 * span) / span * 2 - 1
        gy = (p[..., 0] + self.back) / span * 2 - 1
        return torch.stack([gx, gy], dim=-1)

    def _warp(self, xy: torch.Tensor, yaw: torch.Tensor) -> None:
        dxy_w = xy - self.last_xy
        c, s = torch.cos(self.last_yaw), torch.sin(self.last_yaw)
        dxy = torch.stack([c * dxy_w[:, 0] + s * dxy_w[:, 1], -s * dxy_w[:, 0] + c * dxy_w[:, 1]], dim=-1)
        dyaw = torch.atan2(torch.sin(yaw - self.last_yaw), torch.cos(yaw - self.last_yaw))
        if self.odom_scale_std > 0:
            dxy = dxy * (1 + self.odom_scale_std * torch.randn(self.n, 1, device=self.device))
            dyaw = dyaw + self.odom_yaw_std * torch.randn(self.n, device=self.device)
        dxy = dxy * (1 + self.scale_bias)
        dyaw = dyaw + self.yaw_bias
        # current cell centre -> previous base frame: p_prev = R(dyaw) p + dxy
        c, s = torch.cos(dyaw).view(-1, 1), torch.sin(dyaw).view(-1, 1)
        p = self.cells.unsqueeze(0)
        prev = torch.stack([c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1]], dim=-1) + dxy.unsqueeze(1)
        grid = self._to_norm(prev).view(self.n, self.S, self.S, 2)
        parts = [self.feat, self.conf] + ([self.rgb] if self.rgb is not None else [])
        state = F.grid_sample(torch.cat(parts, dim=1), grid, mode="nearest", padding_mode="zeros", align_corners=False)
        self.feat, self.conf = state[:, : self.C], state[:, self.C : self.C + 1] * self.decay
        if self.rgb is not None:
            self.rgb = state[:, self.C + 1 :]

    @torch.no_grad()
    def step(
        self,
        base_xy: torch.Tensor,
        base_yaw: torch.Tensor,
        feat_map: torch.Tensor,
        viewmats: torch.Tensor,
        K: torch.Tensor,
        width: int,
        height: int,
        image: torch.Tensor | None = None,
    ) -> None:
        """``feat_map`` (n, C, h, w) covers the ``width`` x ``height`` image; ``viewmats`` (n, 4, 4) world->OpenCV camera.
        ``image`` (n, height, width, 3) fills the debug colour grid."""
        fresh = self.fresh.clone()
        self._warp(base_xy, base_yaw)
        self.feat[fresh] = 0.0
        self.conf[fresh] = 0.0
        if self.rgb is not None:
            self.rgb[fresh] = 0.0
        self.last_xy, self.last_yaw = base_xy.clone(), base_yaw.clone()
        self.fresh[:] = False

        # floor points of all cells in world -> camera -> pixels
        c, s = torch.cos(base_yaw).view(-1, 1), torch.sin(base_yaw).view(-1, 1)
        p = self.cells.unsqueeze(0)
        w = torch.stack([c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1]], dim=-1) + base_xy.unsqueeze(1)
        P = torch.cat([w, torch.zeros_like(w[..., :1]), torch.ones_like(w[..., :1])], dim=-1)          # (n, S*S, 4)
        cam = torch.einsum("nij,nkj->nki", viewmats, P)[..., :3]
        z = cam[..., 2]
        u = K[0, 0] * cam[..., 0] / z.clamp_min(1e-3) + K[0, 2]
        v = K[1, 1] * cam[..., 1] / z.clamp_min(1e-3) + K[1, 2]
        visible = (z > 0.2) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        visible &= torch.linalg.norm(p, dim=-1) <= self.max_range
        grid = torch.stack([u / width * 2 - 1, v / height * 2 - 1], dim=-1).unsqueeze(1)             # (n, 1, S*S, 2)
        sampled = F.grid_sample(feat_map.float(), grid, mode="bilinear", align_corners=False)          # (n, C, 1, S*S)
        sampled = sampled.view(self.n, self.C, self.S, self.S)
        vis = visible.view(self.n, 1, self.S, self.S)
        self.feat = torch.where(vis, sampled, self.feat)
        self.conf = torch.where(vis, torch.ones_like(self.conf), self.conf)
        self.seen = vis.float()
        if self.rgb is not None and image is not None:
            col = F.grid_sample(image.permute(0, 3, 1, 2).float(), grid, mode="bilinear", align_corners=False)
            self.rgb = torch.where(vis, col.view(self.n, 3, self.S, self.S), self.rgb)
