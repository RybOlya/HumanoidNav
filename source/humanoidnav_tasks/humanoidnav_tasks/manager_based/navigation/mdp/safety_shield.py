"""Depth-based safety shield between the navigation policy and the walker.

The learned navigator decides where to go; the shield only decides how fast
it may translate. From the head depth image (the G1 carries a RealSense
D435i; in sim the splat + obstacle depth stands in for it) every pixel that
is not floor and lies below head height becomes an obstacle point. Points
inside the robot's swept corridor along the commanded (v_x, v_y) direction
give the free distance ``d`` ahead, and the translational speed is capped at

    v_max = max(0, (d - stop_distance) / time_horizon)

so the robot always keeps ``stop_distance`` of clearance (at the walker's
reaction time ``time_horizon``), independent of what the policy outputs.
Turning (w_z) is never limited, so a stopped robot can still turn away.

Only what the camera sees is protected (90 deg forward FOV): lateral
commands are capped to ``max_blind_lateral`` because the sides are not observed.
"""

from __future__ import annotations

import torch

import isaaclab.utils.math as math_utils

from ..splat.obstacles import pixel_rays


class DepthSafetyShield:
    def __init__(
        self,
        K: torch.Tensor,
        width: int,
        height: int,
        cmd_min: list[float],
        cmd_max: list[float],
        robot_radius: float = 0.35,
        corridor_margin: float = 0.1,
        stop_distance: float = 0.3,
        time_horizon: float = 0.7,
        obstacle_z: tuple[float, float] = (0.08, 1.8),
        max_blind_lateral: float = 0.2,
        stride: int = 2,
    ):
        self.K, self.width, self.height, self.stride = K, width, height, stride
        self.cmd_min = torch.tensor(cmd_min, device=K.device)
        self.cmd_max = torch.tensor(cmd_max, device=K.device)
        self.radius, self.margin = robot_radius, corridor_margin
        self.stop, self.horizon = stop_distance, time_horizon
        self.z_lo, self.z_hi = obstacle_z
        self.max_lat = max_blind_lateral
        self.last_free = None
        self.last_scale = None

    @torch.no_grad()
    def __call__(
        self, cmd: torch.Tensor, depth: torch.Tensor, cam_pos: torch.Tensor, cam_rot: torch.Tensor,
        base_pos: torch.Tensor, base_quat: torch.Tensor,
    ) -> torch.Tensor:
        """``cmd`` (B, 3) policy velocity command -> safe command (B, 3)."""
        cmd = torch.maximum(torch.minimum(cmd, self.cmd_max), self.cmd_min).clone()
        cmd[:, 1] = cmd[:, 1].clamp(-self.max_lat, self.max_lat)
        B, s = cmd.shape[0], self.stride
        rays = pixel_rays(self.K, self.width, self.height, cam_rot).view(B, self.height, self.width, 3)
        rays = rays[:, ::s, ::s].reshape(B, -1, 3)
        d = depth[:, ::s, ::s].reshape(B, -1)
        pts = cam_pos[:, None, :] + d.unsqueeze(-1) * rays
        valid = (d > 0.05) & (pts[..., 2] > self.z_lo) & (pts[..., 2] < self.z_hi)
        rel = pts - base_pos[:, None, :]
        rel = math_utils.quat_apply_inverse(math_utils.yaw_quat(base_quat).unsqueeze(1).expand(-1, rel.shape[1], 4), rel)

        v = cmd[:, :2]
        speed = v.norm(dim=1)
        u = torch.where((speed > 1e-3).unsqueeze(1), v / speed.clamp_min(1e-3).unsqueeze(1),
                        torch.tensor([1.0, 0.0], device=v.device).expand_as(v))
        along = rel[..., 0] * u[:, :1] + rel[..., 1] * u[:, 1:]
        lat = (rel[..., 0] * u[:, 1:] - rel[..., 1] * u[:, :1]).abs()
        inside = valid & (along > 0) & (lat < self.radius + self.margin)
        free = torch.where(inside, along, torch.full_like(along, 1e3)).min(dim=1).values - self.radius
        v_max = ((free - self.stop) / self.horizon).clamp_min(0.0)
        scale = torch.where(speed > v_max, v_max / speed.clamp_min(1e-6), torch.ones_like(speed))
        cmd[:, :2] = v * scale.unsqueeze(1)
        self.last_free, self.last_scale = free, scale
        return cmd
